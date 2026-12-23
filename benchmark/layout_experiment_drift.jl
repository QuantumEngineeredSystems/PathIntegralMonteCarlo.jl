# EXPERIMENT (ADR 0127): how far do worldline centres move out of their cell between rebuilds of a
# cell-sorted index? Reads a state of benchmark/layout_experiment_prepare.jl, runs the canonical
# moves for several numbers of attempts and reports, per interval, the fraction of worldlines whose
# centre bead left its cell and the largest distance it travelled beyond the cell boundary (the skin
# that a stale membership would need), in units of the cell width.
#
#   julia --project=benchmark benchmark/layout_experiment_drift.jl <contact|helium> <N> <state>
using PathIntegralMonteCarlo

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

function excursions(s, cell0, halfL, w, nc)
    N, jc, L = nparticles(s), P.centre_slice(s), s.L
    left, worst = 0, 0.0
    for p in 1:N
        d2 = 0.0
        for d in 1:s.dim
            c0 = (cell0[p][d])
            x = s.r[d, jc, p] + halfL
            lo, hi = c0 * w, (c0 + 1) * w
            # periodic distance beyond the interval [lo, hi) along this axis
            e = minimum(sh -> max(0.0, lo - (x + sh), (x + sh) - hi), (-L, 0.0, L))
            d2 += e^2
        end
        e = sqrt(d2)
        e > 0 && (left += 1)
        worst = max(worst, e)
    end
    return left / N, worst / w
end

function main(args)
    workload, N, state = args[1], parse(Int, args[2]), args[3]
    s = build(workload, N)
    moves = canonical_moves(s)
    open(io -> read_state!(io, s, moves), state)
    nc, halfL = s.cells.ncells, s.L / 2
    w = s.L / nc
    for steps in (N ÷ 4, N, 4N, sweep_steps(s))
        open(io -> read_state!(io, s, moves), state)
        cell0 = [ntuple(d -> P.cell_coord(s.r[d, P.centre_slice(s), p], halfL, s.cells.inv_cell, nc), s.dim) for p in 1:N]
        measure!(s, moves, (); steps)
        f, worst = excursions(s, cell0, halfL, w, nc)
        emit(workload, N, "attempts=$steps", "fraction outside its cell $(round(f; sigdigits = 3)), largest excursion $(round(worst; sigdigits = 3)) cell widths")
    end
    return nothing
end

main(ARGS)

#!/usr/bin/env bash
# EXPERIMENT (ADR 0127): thermalise, record the queries and time the layouts for one workload and N.
# Usage: benchmark/layout_experiment_run.sh <contact|helium> <N> <outdir> [therm_sweeps] [pollute_KiB ...]
# Writes <outdir>/<workload>_<N>.{state,q} once, and <outdir>/<workload>_<N>.p<KiB>.txt per cache
# pollution size (0 = hot caches, 768 = L2 of one Haswell core and more, 4096 = a few MiB of L3).
# Set STEP=<size> to fix the Displace step after thermalisation (see layout_experiment_prepare.jl).
# One thread; run it alone on its core, the timings are the result.
set -euo pipefail
cd "$(dirname "$0")/.."
workload=$1 N=$2 out=$3 therm=${4:-8}
shift $(( $# < 4 ? $# : 4 ))
pol=("$@"); [ ${#pol[@]} -gt 0 ] || pol=(0 768 4096)
mkdir -p "$out"
st="$out/${workload}_${N}"
export JULIA_NUM_THREADS=1
if [ ! -f "$st.state" ]; then
    julia --project=benchmark benchmark/layout_experiment_prepare.jl "$workload" "$N" "$st.state" sweeps="$therm" ${STEP:+displace_step=$STEP} > "$st.prep.log"
fi
if [ ! -f "$st.q" ]; then
    julia --project=benchmark benchmark/layout_experiment_record.jl "$workload" "$N" "$st.state" "$st.q" > "$st.rec.log"
fi
for p in "${pol[@]}"; do
    sweep=0; [ "$p" = 0 ] && sweep=1
    julia --project=benchmark benchmark/layout_experiment.jl "$workload" "$N" state="$st.state" queries="$st.q" \
        nq=3000 reps=7 sweep=$sweep pollute="$p" > "$st.p$p.txt"
done

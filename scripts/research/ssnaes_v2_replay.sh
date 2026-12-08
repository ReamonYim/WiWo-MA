#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out="${SSNAES_V2_OUTPUT:-$PWD/artifacts/scene_specific_action_evolution_v2}"
native="$PWD/.venv-full/bin/python"
torch="/root/anaconda3/envs/pointnet_gpu/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR="$out/cache/triton"
mkdir -p "$out/logs" "$TRITON_CACHE_DIR"

freeze() {
    if [[ ! -s "$out/baseline-integrity.json" ]]; then
        "$native" scripts/research/ssnaes_v2_data.py protect --out "$out"
    fi
    "$native" scripts/research/ssnaes_v2_data.py freeze --out "$out"
}

lanes() {
    local program="$1"
    shift
    local lane worker rc=0
    local ids=()
    for lane in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$lane" "$native" "scripts/research/$program.py" capture --lane "$lane" --out "$out" \
            > "$out/logs/$program-$lane-$(date +%s).log" 2>&1 &
        ids+=("$!")
    done
    for worker in "${ids[@]}"; do
        wait "$worker" || rc=1
    done
    return "$rc"
}

capture() {
    lanes ssnaes_v2_data
}

certify() {
    "$native" scripts/research/ssnaes_v2_reference.py --out "$out"
    "$native" scripts/research/ssnaes_v2_diagnose.py --out "$out"
    MPLCONFIGDIR="$out/cache/mpl" "$native" scripts/research/ssnaes_v2_figure.py --out "$out"
}

model() {
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    "$torch" scripts/research/ssnaes_v2_field.py fit --out "$out"
    "$torch" scripts/research/ssnaes_v2_field.py evaluate --out "$out"
    "$torch" scripts/research/ssnaes_v2_actor_verify.py --out "$out"
}

long() {
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}" "$native" scripts/research/ssnaes_v2_long.py forecast --out "$out"
    lanes ssnaes_v2_long
    "$native" scripts/research/ssnaes_v2_long.py report --out "$out"
}

timing() {
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
    "$native" scripts/research/ssnaes_v2_mechanics.py --out "$out"
    "$torch" scripts/research/ssnaes_v2_numeric.py --out "$out"
    for mode in continuous branch stress; do
        "$native" scripts/research/ssnaes_v2_bench.py "$mode" --out "$out"
    done
    "$torch" scripts/research/ssnaes_v2_operator_timing.py --out "$out"
}

receipt() {
    "$native" scripts/research/ssnaes_v2_receipt.py --out "$out"
}

case "${1:-all}" in
    all) freeze; capture; certify; model; long; timing; receipt ;;
    freeze|capture|certify|model|long|timing|receipt) "$1" ;;
    *) printf 'Usage: %s [all|freeze|capture|certify|model|long|timing|receipt]\n' "$0" >&2; exit 2 ;;
esac

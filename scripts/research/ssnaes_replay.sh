#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

out="${SSNAES_OUTPUT:-$PWD/artifacts/scene_specific_action_evolution_v1}"
native="$PWD/.venv-full/bin/python"
torch="/root/anaconda3/envs/pointnet_gpu/bin/python"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRITON_CACHE_DIR="$out/cache/triton"
mkdir -p "$out/logs" "$TRITON_CACHE_DIR"

stage() {
    local receipt="$1"
    shift
    if [[ ! -s "$out/$receipt" ]]; then
        "$@"
    fi
}

freeze() {
    stage scenario-domain.json "$native" scripts/research/ssnaes_domain.py --out "$out"
    "$native" scripts/research/ssnaes_shards.py --out "$out"
    stage paths/reconvergent.json "$native" scripts/research/ssnaes_paths.py --out "$out"
}

capture() {
    local lane lane_pid failed=0
    local workers=()
    for lane in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$lane" "$native" scripts/research/ssnaes_capture.py --out "$out" --lane "$lane" \
            > "$out/logs/native-$lane-$(date +%s).log" 2>&1 &
        workers+=("$!")
    done
    for lane_pid in "${workers[@]}"; do
        wait "$lane_pid" || failed=1
    done
    return "$failed"
}

fit() {
    stage dataset/manifest.json "$native" scripts/research/ssnaes_pack.py --out "$out"
    export CUDA_VISIBLE_DEVICES=0
    "$torch" scripts/research/ssnaes_physics.py --out "$out"
    stage fit/index.json "$torch" scripts/research/ssnaes_train.py --out "$out"
    "$torch" scripts/research/ssnaes_evaluate.py --out "$out"
}

references() {
    stage mechanical-equivalence.json "$native" scripts/research/ssnaes_mechanical_audit.py --out "$out"
    stage panel-audit.json "$native" scripts/research/ssnaes_reference.py panel --out "$out"
    stage multiplicity-audit.json "$native" scripts/research/ssnaes_reference.py multiplicity --out "$out"
    stage cross-action-reference.json "$native" scripts/research/ssnaes_certify.py --out "$out"
    export CUDA_VISIBLE_DEVICES=0
    stage certified-model-comparison.json "$torch" scripts/research/ssnaes_reference_compare.py --out "$out"
    stage transition-audit.json "$torch" scripts/research/ssnaes_transition_audit.py --out "$out"
    stage operator-parity.json "$torch" scripts/research/ssnaes_validate.py --out "$out"
    stage resident-output-parity.json "$torch" scripts/research/ssnaes_runtime_parity.py --out "$out"
    stage evaluation/baselines.json "$torch" scripts/research/ssnaes_baselines.py --out "$out"
}

timing() {
    export CUDA_VISIBLE_DEVICES=1
    stage propagation-timing.json "$native" scripts/research/ssnaes_profile.py --out "$out"
    stage timing-continuous-affinity.json "$native" scripts/research/ssnaes_bench.py continuous --out "$out" --result "$out/timing-continuous-affinity.json"
    stage timing-branch.json "$native" scripts/research/ssnaes_bench.py branch --out "$out" --result "$out/timing-branch.json"
    stage stress-1000.json "$native" scripts/research/ssnaes_bench.py stress --out "$out" --count 1000 --result "$out/stress-1000.json"
    stage stress-10000.json "$native" scripts/research/ssnaes_bench.py stress --out "$out" --count 10000 --result "$out/stress-10000.json"
}

long() {
    export CUDA_VISIBLE_DEVICES=2
    stage long-holdout/result.json "$native" scripts/research/ssnaes_long.py --out "$out"
}

strong_probe() {
    if [[ -s "$out/strong-actor-probe/result.json" ]]; then
        return
    fi
    local a b failed=0
    CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/ssnaes_strong_probe.py capture --budget 100000 --out "$out" &
    a=$!
    CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/ssnaes_strong_probe.py capture --budget 200000 --out "$out" &
    b=$!
    wait "$a" || failed=1
    wait "$b" || failed=1
    if (( failed )); then return "$failed"; fi
    "$native" scripts/research/ssnaes_strong_probe.py compare --out "$out"
}

receipt() {
    stage study-receipt.json "$native" scripts/research/ssnaes_receipt.py --out "$out"
}

case "${1:-all}" in
    all) freeze; capture; fit; references; long; strong_probe; timing; receipt ;;
    freeze|capture|fit|references|long|strong_probe|timing|receipt) "$1" ;;
    *) printf 'Usage: %s [all|freeze|capture|fit|references|long|strong_probe|timing|receipt]\n' "$0" >&2; exit 2 ;;
esac

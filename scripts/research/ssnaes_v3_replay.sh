#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D=artifacts/scene_specific_action_evolution_v3
NATIVE=.venv-full/bin/python
TORCH=/root/anaconda3/envs/pointnet_gpu/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/$D/cache/triton"
mkdir -p "$D/logs" "$TRITON_CACHE_DIR"

native_capture() {
    local id="$1" script="$2" mode="$3"
    local attempt file run
    run="$D/native/lane-$id/run.json"
    if [[ "$script" == ssnaes_v3_long ]]; then
        run="$D/long/lane-$id/run.json"
    fi
    for attempt in 1 2 3 4 5 6; do
        file="$D/logs/$script-lane-$id-attempt-$attempt"
        if [[ -f "$run" && ! -f "$file.previous.json" ]]; then cp "$run" "$file.previous.json"; fi
        if CUDA_VISIBLE_DEVICES="$id" "$NATIVE" "scripts/research/$script.py" "$mode" --lane "$id" >> "$file.log" 2>&1; then
            return 0
        fi
    done
    return 1
}

four_lanes() {
    local lane status=0
    local -a jobs=()
    for lane in 0 1 2 3; do
        native_capture "$lane" "$@" &
        jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job" || status=1; done
    return "$status"
}

case "${1:-all}" in
    verify)
        "$NATIVE" scripts/research/ssnaes_v3_data.py verify
        .venv-full/bin/pytest -q tests/platform/test_physics.py tests/platform/test_native_contract.py tests/neural_sim_v3/test_native_protocol.py
        ;;
    capture)
        "$NATIVE" scripts/research/ssnaes_v3_data.py freeze
        "$NATIVE" scripts/research/ssnaes_v3_data.py pack
        four_lanes ssnaes_v3_data capture
        ;;
    certify)
        export CUDA_VISIBLE_DEVICES=0
        "$TORCH" scripts/research/ssnaes_v3_actor.py --lane 0 --lanes 1
        "$NATIVE" scripts/research/ssnaes_v3_reference.py higher
        "$NATIVE" scripts/research/ssnaes_v3_reference.py common
        "$NATIVE" scripts/research/ssnaes_v3_reference.py closure
        "$NATIVE" scripts/research/ssnaes_v3_closure_check.py
        "$NATIVE" scripts/research/ssnaes_v3_reference.py mixed-bank
        ;;
    fit)
        CUDA_VISIBLE_DEVICES=0 "$TORCH" scripts/research/ssnaes_v3_fit.py fit
        ;;
    evaluate)
        CUDA_VISIBLE_DEVICES=0 "$TORCH" scripts/research/ssnaes_v3_fit.py evaluate
        CUDA_VISIBLE_DEVICES=0 "$TORCH" scripts/research/ssnaes_v3_visibility.py
        "$NATIVE" scripts/research/ssnaes_v3_support_audit.py
        ;;
    long)
        CUDA_VISIBLE_DEVICES=0 "$NATIVE" scripts/research/ssnaes_v3_long.py forecast
        four_lanes ssnaes_v3_long capture
        "$NATIVE" scripts/research/ssnaes_v3_long.py report
        ;;
    performance)
        export CUDA_VISIBLE_DEVICES=0
        "$TORCH" scripts/research/ssnaes_v3_numeric.py
        "$TORCH" scripts/research/ssnaes_v3_mixed_check.py
        "$TORCH" scripts/research/ssnaes_v3_fusion_check.py
        "$TORCH" scripts/research/ssnaes_v3_operator_timing.py
        "$TORCH" scripts/research/ssnaes_v3_sparse_actor.py
        "$TORCH" scripts/research/ssnaes_v3_resident_breakdown.py
        "$NATIVE" scripts/research/ssnaes_v3_paired_step.py
        "$NATIVE" scripts/research/ssnaes_v3_bench.py continuous
        "$NATIVE" scripts/research/ssnaes_v3_bench.py branch
        "$NATIVE" scripts/research/ssnaes_v3_bench.py stress-1000
        "$NATIVE" scripts/research/ssnaes_v3_bench.py stress-10000
        ;;
    receipt)
        "$NATIVE" scripts/research/ssnaes_v3_report_results.py
        "$NATIVE" scripts/research/ssnaes_v3_receipt.py
        ;;
    all)
        for stage in verify capture certify fit evaluate long performance receipt; do "$0" "$stage"; done
        ;;
    *) printf 'Unknown stage %s\n' "$1" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
stage=${1:-all}
out=${2:-"$PWD/artifacts/neural_wireless_environment_v4-replay"}
out=$(realpath -m "$out")
case "$out" in
    "$PWD"/artifacts/neural_wireless_environment_v4*) ;;
    *) printf 'V4 output must be a V4 directory within project artifacts.\n' >&2; exit 2 ;;
esac
native="$PWD/.venv-full/bin/python"
torch=/root/anaconda3/envs/pointnet_gpu/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRITON_CACHE_DIR="$out/cache/triton"
mkdir -p "$out/logs"

ensure() {
    local artifact=$1
    shift
    if [[ ! -s "$out/$artifact" ]]; then
        "$@"
    fi
}

completed() {
    [[ -s "$1" ]] && "$native" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1]))["status"]!="completed")' "$1"
}

collect() {
    local lane pid rc=0
    local -a pids=()
    ensure plan.json "$native" scripts/research/dcn4_capture.py freeze --out "$out"
    for lane in 0 1 2 3; do
        if completed "$out/native/lane-$lane/run.json"; then
            continue
        fi
        CUDA_VISIBLE_DEVICES="$lane" "$native" scripts/research/dcn4_capture.py capture --lane "$lane" --out "$out" \
            >>"$out/logs/native-$lane.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=1
    done
    return "$rc"
}

fit() {
    ensure static-bvh.json "$native" scripts/research/dcn4_city.py --out "$out"
    ensure actor-faces.json "$native" scripts/research/dcn4_actor_assets.py --out "$out"
    ensure cert15-audit.json env CUDA_VISIBLE_DEVICES=0 "$torch" scripts/research/dcn4_spatial_audit.py --out "$out"
    ensure actor-rejection.json env CUDA_VISIBLE_DEVICES=1 "$torch" scripts/research/dcn4_actor_audit.py --out "$out"
    ensure design/train-packets.json "$native" scripts/research/dcn4_design.py --out "$out"
    ensure actor-dictionary.json env CUDA_VISIBLE_DEVICES=2 "$torch" scripts/research/dcn4_dictionary.py --out "$out"
    ensure data/manifest.json "$native" scripts/research/dcn4_data.py --out "$out"
    ensure fit/fit.json env CUDA_VISIBLE_DEVICES=0 "$torch" scripts/research/dcn4_eval.py fit --out "$out"
    ensure evaluation/results.json env CUDA_VISIBLE_DEVICES=0 "$torch" scripts/research/dcn4_eval.py eval --out "$out"
}

check_reference() {
    if ! completed "$out/probe-200k/cert-15/run.json"; then
        CUDA_VISIBLE_DEVICES=0 "$native" scripts/research/dcn4_reference.py capture --group cert-15 --out "$out"
    fi
    if ! completed "$out/probe-200k/space-14/run.json"; then
        CUDA_VISIBLE_DEVICES=1 "$native" scripts/research/dcn4_reference.py capture --group space-14 --out "$out"
    fi
    ensure reference-audit.json "$native" scripts/research/dcn4_reference.py evaluate --out "$out"
    ensure multiplicity-audit.json "$native" scripts/research/dcn4_multiplicity.py --out "$out"
    ensure numeric-parity.json env CUDA_VISIBLE_DEVICES=2 "$torch" scripts/research/dcn4_validate.py --out "$out"
    ensure gpu-components.json env CUDA_VISIBLE_DEVICES=2 "$torch" scripts/research/dcn4_components.py --out "$out"
    ensure visibility-probes.npz "$native" scripts/research/dcn4_visibility_parity.py cpu --out "$out"
    ensure visibility-parity.json env CUDA_VISIBLE_DEVICES=2 "$torch" scripts/research/dcn4_visibility_parity.py cuda --out "$out"
    ensure rzf.json "$native" scripts/research/dcn4_compare.py wireless --out "$out"
    ensure motion-decomposition.json env CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/dcn4_compare.py motion --out "$out"
    ensure mechanical-ladder/result.json env CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn4_multiscale.py --out "$out"
    ensure holdout-plan.json "$native" scripts/research/dcn4_holdout.py plan --out "$out"
    ensure holdout/route/result.json env CUDA_VISIBLE_DEVICES=3 "$native" scripts/research/dcn4_holdout.py route --out "$out"
    ensure holdout/policy/result.json env CUDA_VISIBLE_DEVICES=1 "$native" scripts/research/dcn4_holdout.py policy --out "$out"
    ensure holdout/paired-baselines.json env CUDA_VISIBLE_DEVICES=2 "$native" scripts/research/dcn4_compare.py holdout --out "$out"
}

benchmark() {
    local tag size
    for tag in continuous branch; do
        ensure "timing-$tag.json" env CUDA_VISIBLE_DEVICES=0 "$native" scripts/research/dcn4_bench.py "$tag" \
            --out "$out" --result "$out/timing-$tag.json"
    done
    for size in 1000 10000; do
        ensure "stress-$size.json" env CUDA_VISIBLE_DEVICES=0 "$native" scripts/research/dcn4_bench.py stress \
            --out "$out" --count "$size" --result "$out/stress-$size.json"
    done
}

case "$stage" in
    collect) collect ;;
    fit) fit ;;
    reference) check_reference ;;
    benchmark) benchmark ;;
    receipt) ensure study-receipt.json "$native" scripts/research/dcn4_receipt.py --out "$out" ;;
    all)
        collect
        fit
        check_reference
        benchmark
        ensure study-receipt.json "$native" scripts/research/dcn4_receipt.py --out "$out"
        ;;
    *) printf 'Usage: %s {collect|fit|reference|benchmark|receipt|all} [V4-artifact-directory]\n' "$0" >&2; exit 2 ;;
esac

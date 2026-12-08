# Shared interpreter and device selection for migration entry points.
WIWO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export WIWO_ROOT
resolve_python() {
    local selected="$1" fallback="$2"
    if [[ -z "$selected" ]]; then selected="$fallback"; fi
    if [[ "$selected" == */* ]]; then
        [[ -x "$selected" ]] || return 1
        realpath -ms -- "$selected"
    else
        command -v -- "$selected"
    fi
}
WIWO_RT_PYTHON="$(resolve_python "${WIWO_RT_PYTHON:-${WIWO_PYTHON:-}}" "$WIWO_ROOT/.venv-full/bin/python")" || WIWO_RT_PYTHON=
WIWO_TORCH_PYTHON="$(resolve_python "${WIWO_TORCH_PYTHON:-}" "$WIWO_ROOT/.venv-torch/bin/python")" || WIWO_TORCH_PYTHON=
export WIWO_RT_PYTHON WIWO_TORCH_PYTHON
export OPENBLAS_NUM_THREADS="${WIWO_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${WIWO_BLAS_THREADS:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

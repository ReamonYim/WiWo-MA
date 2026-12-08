#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/context.sh"
cd "$WIWO_ROOT"
if [[ "${1:-}" == --reuse ]]; then
    : "${WIWO_RT_PYTHON:?Set WIWO_RT_PYTHON}"
    : "${WIWO_TORCH_PYTHON:?Set WIWO_TORCH_PYTHON}"
else
    if [[ -z "$WIWO_RT_PYTHON" ]]; then
        "${WIWO_RT_BASE:-python3.11}" -m venv --copies .venv-full
        WIWO_RT_PYTHON="$WIWO_ROOT/.venv-full/bin/python"
    fi
    if [[ -z "$WIWO_TORCH_PYTHON" ]]; then
        "${WIWO_TORCH_BASE:-python3.10}" -m venv --copies .venv-torch
        WIWO_TORCH_PYTHON="$WIWO_ROOT/.venv-torch/bin/python"
    fi
    "$WIWO_RT_PYTHON" -m pip install -r requirements/rt-migration.txt -e .
    "$WIWO_TORCH_PYTHON" -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
        torch==2.11.0+cu126 torchvision==0.26.0+cu126 torchaudio==2.11.0+cu126
    "$WIWO_TORCH_PYTHON" -m pip install -r requirements/torch-migration.txt
fi
export WIWO_RT_PYTHON WIWO_TORCH_PYTHON
"$WIWO_RT_PYTHON" -m pip check
"$WIWO_TORCH_PYTHON" -m pip check
exec scripts/setup/wiwo doctor

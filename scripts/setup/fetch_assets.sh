#!/usr/bin/env bash
# Copy from the user's authorized host or local archive, with partial reuse.
set -euo pipefail
if [[ $# != 2 ]]; then
    printf 'Usage: %s AUTHORIZED_DIRECTORY LOCAL_DIRECTORY\n' "$0" >&2
    exit 2
fi
install -d -m 700 -- "$2"
rsync -rt --partial --info=progress2 -- "${1%/}/" "$2/"
(cd -- "$2" && sha256sum --check SHA256SUMS)

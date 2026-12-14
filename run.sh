#!/usr/bin/env bash
# GPU benchmark only. No implicit fallback to the archived data.
set -euo pipefail
exec python3 "$(dirname "${BASH_SOURCE[0]}")/benchmark.py" "$@"

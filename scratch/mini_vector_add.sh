#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/mini.sh" "${1:-all}" vector_add

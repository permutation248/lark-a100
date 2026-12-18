#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/mini.sh" bug "${1:-all}"

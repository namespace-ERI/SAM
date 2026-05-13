#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MULTI_AGENT_SETTING=swarm_multi_agent exec "$SCRIPT_DIR/run_task.sh" "$@"


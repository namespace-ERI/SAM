#!/usr/bin/env bash
set -euo pipefail

# Simple Elasticsearch launcher (Docker-based).
# Adjust ES_VERSION or DATA_DIR if needed.

ES_VERSION="${ES_VERSION:-8.12.2}"
CONTAINER_NAME="${CONTAINER_NAME:-es}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_DIR="${DATA_DIR:-$SAM_ROOT/data_process/index/.esdata}"
HTTP_PORT="${HTTP_PORT:-9200}"
TRANSPORT_PORT="${TRANSPORT_PORT:-9300}"

mkdir -p "$DATA_DIR"

echo "Starting Elasticsearch ${ES_VERSION} on ports ${HTTP_PORT}/${TRANSPORT_PORT}..."
echo "Data dir: ${DATA_DIR}"

docker run -d --name "${CONTAINER_NAME}" \
  -p "${HTTP_PORT}:9200" -p "${TRANSPORT_PORT}:9300" \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms1g -Xmx1g" \
  -v "${DATA_DIR}:/usr/share/elasticsearch/data" \
  "docker.elastic.co/elasticsearch/elasticsearch:${ES_VERSION}"

echo "Elasticsearch started. Check: curl http://localhost:${HTTP_PORT}"

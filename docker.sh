#!/usr/bin/env bash
set -euo pipefail

docker run \
    -p 8000:8000 \
    --name ais_server \
    -v "$(pwd)/config:/app/config" \
    hkai-ai:latest

#!/bin/sh
set -eu
cd "$(dirname "$0")"
if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  printf '%s\n' 'The full app needs Docker Compose. For the standalone call studio, open Start Voice QA.command.'
  exit 1
fi
echo 'Building the full app. The first build downloads dependencies.'
docker compose up --build -d
for i in $(seq 1 120); do
  if curl --silent --fail --max-time 1 http://127.0.0.1:8080/ready >/dev/null; then
    echo 'Open http://127.0.0.1:8080/costs. To stop the app, run docker compose down from this folder.'
    open http://127.0.0.1:8080/costs
    exit 0
  fi
  sleep 1
done
docker compose logs --tail=40 qa
exit 1

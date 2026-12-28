#!/usr/bin/env bash
# Start the image, then check that it routes, runs a model and is not root.
# Usage: scripts/check_docker_image.sh IMAGE
set -euo pipefail

image=${1:?usage: $0 IMAGE}
container=$(docker run -d -p 127.0.0.1::8000 "$image")
trap 'docker logs "$container"; docker rm -f "$container" >/dev/null' EXIT
url="http://$(docker port "$container" 8000/tcp | head -1)"

# The container has no saved model, so it trains one before it answers.
for _ in $(seq 60); do
  if curl -sf "$url/ready" >/dev/null; then break; fi
  sleep 1
done

body='{"task_type": "code", "difficulty": 0.8, "max_cost_usd": 0.005}'
post() { curl -sSf -X POST "$url/$1" -H 'Content-Type: application/json' -d "$2"; }

curl -sSf "$url/health"
post route "$body" | python3 -c '
import json, sys
d = json.load(sys.stdin)
excluded = {c["model_id"]: c["exclusion_reason"] for c in d["candidates"]}
assert excluded["local-strong"] == "exceeds_max_cost", excluded
assert d["selected_model"] in ("local-cheap", "local-balanced"), d
print("\nroute:", d["selected_model"])'
post infer '{"task_type": "qa", "difficulty": 0.2, "max_retries": 5}' | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["success"], d
print("infer:", d["decision"]["selected_model"], d["quality"])'
test "$(docker exec "$container" id -u)" != 0
echo "Image works."

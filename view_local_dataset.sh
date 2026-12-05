#!/usr/bin/env bash
# Export with LeRobot, then use the official Rerun web viewer with SwiftShader.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset_dir="${1:-/home/hwx/.cache/huggingface/lerobot/local/right_col_and_rotate_enhanced_20261114_203557}"
episode="${2:-1}"
export PATH="$project_dir/.venv/bin:$PATH"
command -v google-chrome >/dev/null || { echo 'google-chrome is required' >&2; exit 1; }
repo_id="local/$(basename -- "$dataset_dir")"
output_dir="$project_dir/.cache/dataset-viz"
python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id "$repo_id" --root "$dataset_dir" \
  --episode-index "$episode" --num-workers 0 \
  --save 1 --output-dir "$output_dir"
# Use two free local ports so an existing viewer can remain open.
read -r grpc_port web_port < <(python - <<'PY'
import socket
with socket.socket() as grpc, socket.socket() as web:
    grpc.bind(('127.0.0.1', 0))
    web.bind(('127.0.0.1', 0))
    print(grpc.getsockname()[1], web.getsockname()[1])
PY
)
rerun "$output_dir/${repo_id//\//_}_episode_${episode}.rrd" \
  --serve-web --bind 127.0.0.1 --port "$grpc_port" --web-viewer-port "$web_port" &
viewer_pid=$!
trap 'kill "$viewer_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=false
for ((attempt=0; attempt<100; attempt++)); do
  kill -0 "$viewer_pid" 2>/dev/null || { wait "$viewer_pid"; exit 1; }
  if curl --silent --fail --max-time 1 --output /dev/null "http://127.0.0.1:$web_port/"; then
    ready=true
    break
  fi
  sleep 0.2
done
[[ "$ready" == true ]] || { echo 'Rerun web server did not become ready' >&2; exit 1; }
viewer_url="http://127.0.0.1:$web_port/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A$grpc_port%2Fproxy&renderer=webgl"
echo "Rerun viewer: $viewer_url"
echo 'Keep this terminal open. Press Ctrl+C to stop the viewer server.'
google-chrome --user-data-dir="$output_dir/browser-profile" \
  --no-first-run --no-default-browser-check \
  --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader \
  --app="$viewer_url" > "$output_dir/browser.log" 2>&1 &
wait "$viewer_pid"

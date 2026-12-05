#!/usr/bin/env bash
# Forward the local Zenoh port to the policy server host.
# The server listens on 127.0.0.1:17447 only. Leave this process running.
set -euo pipefail
PI05_SERVER="${PI05_SERVER:-user@robottwin}"
exec ssh -N -T \
  -o BatchMode=yes \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -L 127.0.0.1:17447:127.0.0.1:17447 \
  "$PI05_SERVER"

#!/usr/bin/env bash
# Installs Apollo the way Ollama installs itself: the program in /usr/local/bin (so `apollo` works in every terminal)
# and a systemd service that runs its server from boot. Run it from the repository after `cargo build --release`, and
# again after each rebuild to put the new build in place. Asks for sudo.
#
#   ./install.sh            install (or update) and start the service
#   ./install.sh --remove   stop and remove the service and the program (~/.apollo, with its models, stays)
set -euo pipefail

BIN=/usr/local/bin/apollo
UNIT=/etc/systemd/system/apollo.service
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$HERE/target/release/apollo"
# Apollo keeps its models and settings in the home folder of whoever runs it: the service runs as you.
RUN_AS="${SUDO_USER:-$USER}"
RUN_HOME="$(getent passwd "$RUN_AS" | cut -d: -f6)"

if [ "${1:-}" = "--remove" ]; then
  sudo systemctl disable --now apollo.service 2>/dev/null || true
  sudo rm -f "$UNIT" "$BIN"
  sudo systemctl daemon-reload
  echo "Removed the apollo service and $BIN. Your models and settings in $RUN_HOME/.apollo are still there."
  exit 0
fi

[ -x "$BUILD" ] || { echo "No build at $BUILD: run cargo build --release first." >&2; exit 1; }

# A server already running outside the service (apollo serve) would hold the port: stop it first.
if [ -f "$RUN_HOME/.apollo/apollo.pid" ] && ! systemctl is-active --quiet apollo.service; then
  "$BUILD" stop || true
fi

sudo install -m 0755 "$BUILD" "$BIN"
sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=Apollo (llama.cpp's llama-server, managed)
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_AS
Environment=HOME=$RUN_HOME
ExecStart=$BIN serve --foreground
# Again only after a crash: \`apollo stop\` ends it until the next boot or \`sudo systemctl start apollo\`.
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable apollo.service >/dev/null
sudo systemctl restart apollo.service

for _ in $(seq 1 60); do
  # (Read in full first: grep -q stops reading at its match, and with pipefail that fails the check.)
  status="$("$BIN" status 2>/dev/null || true)"
  if grep -q "Server: running" <<<"$status"; then
    echo "Installed $("$BIN" --version 2>/dev/null || echo apollo) to $BIN; the apollo service runs it from boot."
    "$BIN" status | head -2
    exit 0
  fi
  sleep 1
done
echo "Installed to $BIN, but the service didn't answer within a minute: journalctl -u apollo -n 50" >&2
exit 1

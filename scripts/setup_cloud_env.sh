#!/usr/bin/env bash
# Idempotent cloud environment setup for PRIDA-TAKON/3DSCAN.
# Covers:
#   - Node.js dependencies for the Next.js PWA/frontend (frontend/)
#   - Lightweight Python .venv for firmware/protocol tooling and tests
#     (heavy GPU deps like PyTorch/COLMAP/Taichi live in Docker/RunPod)
#   - Checks for optional env vars without hardcoding any secrets.
#
# Safe to run repeatedly on fresh Ubuntu cloud VMs.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[env-setup] Repository root: $REPO_ROOT"

# 1. Allow non-interactive shells to pick up PATH exports in ~/.bashrc
if [ -f "$HOME/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
fi

# 2. Python virtual environment + lightweight dev/firmware/test tools
VENV_DIR="$REPO_ROOT/.venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[env-setup] Creating Python venv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi

echo "[env-setup] Ensuring Python dev/firmware tools in .venv..."
"$VENV_DIR/bin/pip" install --quiet --disable-pip-version-check --no-input \
  pytest \
  numpy \
  pillow \
  requests \
  websockets \
  esptool \
  mpremote

PATH_EXPORT="export PATH=\"$VENV_DIR/bin:\$PATH\""
if [ -f "$HOME/.bashrc" ]; then
  grep -qxF "$PATH_EXPORT" "$HOME/.bashrc" || echo "$PATH_EXPORT" >> "$HOME/.bashrc"
else
  echo "$PATH_EXPORT" > "$HOME/.bashrc"
fi
export PATH="$VENV_DIR/bin:$PATH"

# 3. Frontend (Next.js PWA) dependencies
if [ -f "$REPO_ROOT/frontend/package.json" ]; then
  if [ -d "$REPO_ROOT/frontend/node_modules" ] && [ "$REPO_ROOT/frontend/node_modules" -nt "$REPO_ROOT/frontend/package-lock.json" ]; then
    echo "[env-setup] frontend/node_modules already up to date."
  else
    echo "[env-setup] Installing frontend dependencies..."
    if [ -f "$REPO_ROOT/frontend/package-lock.json" ]; then
      npm --prefix "$REPO_ROOT/frontend" ci --no-audit --no-fund --silent
    else
      npm --prefix "$REPO_ROOT/frontend" install --no-audit --no-fund --silent
    fi
  fi
fi

# 4. Run fast smoke tests
echo "[env-setup] Running Alpha-B firmware/WebSocket smoke tests..."
"$VENV_DIR/bin/python" -m py_compile \
  firmware/common/ws_server.py \
  firmware/alpha_b/boot.py \
  firmware/alpha_b/main.py \
  wokwi-alpha-b-simulation/src/ws_server.py \
  wokwi-alpha-b-simulation/src/boot.py \
  wokwi-alpha-b-simulation/src/main.py
"$VENV_DIR/bin/python" -m unittest tests/test_alpha_b_ws.py -v

# 5. Report optional environment variables (never prints secret values)
echo "[env-setup] Optional environment variable check:"
for var in SUPABASE_URL SUPABASE_KEY NEXT_PUBLIC_SUPABASE_URL NEXT_PUBLIC_SUPABASE_ANON_KEY WOKWI_CLI_TOKEN; do
  if [ -n "${!var:-}" ]; then
    echo "  - $var: set"
  else
    echo "  - $var: unset (optional for local/offline dev)"
  fi
done

echo "[env-setup] Done. Cloud environment is ready."

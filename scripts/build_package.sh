#!/usr/bin/env bash
# Build the distributable CodeForge wheel: UI compiled + bundled into the
# package, bridge script included. Output lands in dist/.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> building frontend"
(cd frontend && npm run build)

echo "==> bundling UI into the package (codeforge/ui)"
rm -rf codeforge/ui
cp -R frontend/dist codeforge/ui

echo "==> bundling the local bridge"
cp ../claude_service.js codeforge/bridge/claude_service.js 2>/dev/null || true

echo "==> building wheel"
PY="${CODEFORGE_PYTHON:-python3}"
"$PY" -m pip install --quiet build
rm -rf dist build *.egg-info
"$PY" -m build --wheel

echo "==> done:"
ls -lh dist/

RELEASE_DIR="${CODEFORGE_RELEASE_DIR:-$HOME/CodeForge-Release}"
echo "==> copying build to release folder ($RELEASE_DIR)"
mkdir -p "$RELEASE_DIR"
cp -R dist/. "$RELEASE_DIR/"
echo "==> release folder:"
ls -lh "$RELEASE_DIR"

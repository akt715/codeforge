#!/usr/bin/env bash
#
# check_ui_build.sh — verify the running CodeForge server is serving the latest
# built UI, and fix it when it isn't.
#
# The server (codeforge/api/app.py) serves the UI from the FIRST of these that
# exists:
#     1. codeforge/ui/          (the bundled package copy — build_package.sh)
#     2. frontend/dist/         (a plain `npm run build`)
# So a `npm run build` alone does NOT update what the server serves while a
# stale codeforge/ui/ is present. This script surfaces that mismatch and can
# rebuild + sync so the served bundle matches your source.
#
# Usage:
#   scripts/check_ui_build.sh            # check only; non-zero exit if stale
#   scripts/check_ui_build.sh --fix      # rebuild frontend + sync codeforge/ui
#   scripts/check_ui_build.sh --sync     # sync codeforge/ui from existing dist (no rebuild)
#   PORT=8100 scripts/check_ui_build.sh  # override the server port (default 8100)

set -euo pipefail

# ---- locate the project root (this script lives in codeforge/scripts) --------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"          # .../codeforge
cd "$ROOT"

PORT="${PORT:-${CODEFORGE_PORT:-8100}}"
BASE="http://localhost:${PORT}"
DIST="frontend/dist"
PKG_UI="codeforge/ui"

MODE="check"
case "${1:-}" in
  --fix)  MODE="fix" ;;
  --sync) MODE="sync" ;;
  "" )    MODE="check" ;;
  * ) echo "unknown option: $1" >&2; echo "use --fix, --sync, or no argument" >&2; exit 2 ;;
esac

# ---- small helpers -----------------------------------------------------------
bundle_of_index() {              # extract the index-*.js hash from an index.html
  grep -oE 'assets/index-[A-Za-z0-9_-]+\.js' "$1" 2>/dev/null | head -1
}
served_bundle() {                # what the LIVE server hands back at /
  curl -fsS -m 5 "$BASE/" 2>/dev/null | grep -oE 'assets/index-[A-Za-z0-9_-]+\.js' | head -1
}
green() { printf '\033[32m%s\033[0m\n' "$*"; }
red()   { printf '\033[31m%s\033[0m\n' "$*"; }
yellow(){ printf '\033[33m%s\033[0m\n' "$*"; }

rebuild() {
  echo "==> npm run build"
  ( cd frontend && npm run build )
}
sync_pkg_ui() {
  # Mirror build_package.sh: the server prefers codeforge/ui when it exists.
  echo "==> syncing $PKG_UI from $DIST"
  rm -rf "$PKG_UI"
  cp -R "$DIST" "$PKG_UI"
}

# ---- act on the mode ---------------------------------------------------------
if [ "$MODE" = "fix" ]; then
  rebuild
  sync_pkg_ui
elif [ "$MODE" = "sync" ]; then
  if [ ! -f "$DIST/index.html" ]; then
    red "no $DIST/index.html — run a build first (or use --fix)"; exit 1
  fi
  sync_pkg_ui
fi

# ---- report the three sources of truth --------------------------------------
echo
echo "── UI build status (port $PORT) ─────────────────────────────"

DIST_BUNDLE="$(bundle_of_index "$DIST/index.html" || true)"
PKG_BUNDLE=""
[ -f "$PKG_UI/index.html" ] && PKG_BUNDLE="$(bundle_of_index "$PKG_UI/index.html" || true)"

printf '  %-28s %s\n' "fresh build (frontend/dist):" "${DIST_BUNDLE:-<none — never built>}"
if [ -f "$PKG_UI/index.html" ]; then
  printf '  %-28s %s\n' "bundled copy (codeforge/ui):" "${PKG_BUNDLE:-<no index.html>}"
  yellow "  note: codeforge/ui exists, so the server serves THIS, not frontend/dist"
else
  printf '  %-28s %s\n' "bundled copy (codeforge/ui):" "<absent — server uses frontend/dist>"
fi

# What SHOULD be served = the copy the server actually prefers.
EXPECTED="${PKG_BUNDLE:-$DIST_BUNDLE}"

SERVED="$(served_bundle || true)"
if [ -z "$SERVED" ]; then
  printf '  %-28s %s\n' "served by server:" "<server not reachable on $BASE>"
  yellow "  (start it with ./run.sh, then re-run this check)"
  echo "─────────────────────────────────────────────────────────────"
  # Can't compare against a live server; base the verdict on files on disk.
  if [ -n "$PKG_BUNDLE" ] && [ "$PKG_BUNDLE" != "$DIST_BUNDLE" ]; then
    red "STALE: codeforge/ui ($PKG_BUNDLE) differs from frontend/dist ($DIST_BUNDLE)."
    echo "Fix:  scripts/check_ui_build.sh --sync   (or --fix to rebuild first)"
    exit 1
  fi
  green "On disk, the served copy matches the latest build."
  exit 0
fi

printf '  %-28s %s\n' "served by server:" "$SERVED"
echo "─────────────────────────────────────────────────────────────"

# ---- verdict -----------------------------------------------------------------
if [ "$SERVED" = "$EXPECTED" ] && [ "$EXPECTED" = "$DIST_BUNDLE" ]; then
  green "UP TO DATE: server is serving the latest build ($SERVED)."
  echo "If the browser still shows old behavior, hard-reload (Cmd+Shift+R)."
  exit 0
fi

red "STALE: the server is not serving your latest build."
[ "$SERVED" != "$EXPECTED" ] && \
  echo "  • server serves $SERVED but the preferred on-disk copy is $EXPECTED"
[ "$EXPECTED" != "$DIST_BUNDLE" ] && \
  echo "  • the copy the server prefers ($EXPECTED) is older than frontend/dist ($DIST_BUNDLE)"
echo
echo "Fix it with:"
echo "  scripts/check_ui_build.sh --fix    # rebuild frontend + sync codeforge/ui"
echo "  scripts/check_ui_build.sh --sync   # sync codeforge/ui from an existing build"
echo "Then hard-reload the browser (Cmd+Shift+R). No server restart is needed —"
echo "the server reads index.html and /assets from disk on each request."
exit 1

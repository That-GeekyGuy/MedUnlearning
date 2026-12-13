#!/usr/bin/env bash
# Purpose: ship git HEAD to the GPU server and run commands there (nothing runs on the laptop).
# Inputs: subcommand `sync`, or `run <command...>`; ssh alias `gpu` must work non-interactively.
# Outputs: /workspace/v2 on the server holds HEAD plus a COMMIT file; sha256 of the archive is printed on both sides.
# Claims: none (infrastructure).
# Spec: none (infrastructure).
set -euo pipefail

REMOTE_DIR=/workspace/v2
KEEP="./.venv ./data ./.uv-cache ./.incoming"   # survive a sync

sync_tree() {
  local tmp sha_local sha_remote sha
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' RETURN
  git rev-parse HEAD > "$tmp/COMMIT"
  git archive --format=tar HEAD > "$tmp/head.tar"
  sha_local="$(sha256sum "$tmp/head.tar" | cut -d' ' -f1)"
  echo "local  sha256 $sha_local"
  ssh gpu "mkdir -p $REMOTE_DIR/.incoming"
  scp -q "$tmp/head.tar" "$tmp/COMMIT" "gpu:$REMOTE_DIR/.incoming/"
  sha_remote="$(ssh gpu "sha256sum $REMOTE_DIR/.incoming/head.tar | cut -d' ' -f1")"
  echo "remote sha256 $sha_remote"
  [ "$sha_local" = "$sha_remote" ] || { echo "sha256 mismatch" >&2; exit 1; }
  # drop everything previously shipped (so deleted files disappear) except the keep list, then extract
  ssh gpu "cd $REMOTE_DIR && find . -mindepth 1 -maxdepth 1 $(for k in $KEEP; do printf '! -path %s ' "$k"; done) -exec rm -rf {} + \
    && tar -xf .incoming/head.tar && cp .incoming/COMMIT COMMIT"
  echo "synced commit $(cat "$tmp/COMMIT")"
}

case "${1:-}" in
  sync) sync_tree ;;
  run)
    shift
    [ $# -gt 0 ] || { echo "usage: remote.sh run <command...>" >&2; exit 2; }
    sync_tree
    ssh gpu "cd $REMOTE_DIR && export UV_CACHE_DIR=$REMOTE_DIR/.uv-cache UV_LINK_MODE=copy \
      PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && $(printf '%q ' "$@")"
    ;;
  *) echo "usage: remote.sh sync | run <command...>" >&2; exit 2 ;;
esac

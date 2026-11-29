#!/usr/bin/env bash
# Attach David's trained network to a release as head-start.pt (#73): the fan app downloads it
# from the latest release on first start. Only the network's checkpoint goes up: never the ROM,
# the lessons, or the recordings.
#   scripts/release-head-start.sh v0.23.0
set -euo pipefail
tag="${1:?usage: scripts/release-head-start.sh vX.Y.Z}"
src="$(dirname "$0")/../runs/Level1-1/latest.pt"
[ -f "$src" ] || { echo "No checkpoint at $src"; exit 1; }
tmp="$(mktemp -d)/head-start.pt"
cp "$src" "$tmp"
gh release upload "$tag" "$tmp" --clobber
echo "head-start.pt ($(du -h "$tmp" | cut -f1)) attached to $tag"

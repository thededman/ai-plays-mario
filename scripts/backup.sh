#!/usr/bin/env bash
# Back up everything training has learnt (the runs/ folder) to a dated folder.
#
#   scripts/backup.sh                      # into ~/AI-Plays-Mario-backups/
#   scripts/backup.sh /Volumes/MyDrive     # or anywhere else
#
# Safe while training runs: the history database is copied with SQLite's own backup, and the
# network (latest.pt) is only ever replaced whole, never half-written.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -d runs ]; then
  echo "Nothing to back up yet: there is no runs/ folder."
  exit 1
fi
dest="${1:-$HOME/AI-Plays-Mario-backups}/runs-$(date +%Y-%m-%d-%H%M)"
mkdir -p "$dest"
if [ -f runs/mario.db ]; then
  sqlite3 runs/mario.db ".backup '$dest/mario.db'"
fi
rsync -a --exclude mario.db --exclude train.lock --exclude .DS_Store runs/ "$dest/"
echo "Backed up to $dest ($(du -sh "$dest" | cut -f1))"

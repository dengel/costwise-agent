#!/usr/bin/env bash
# Download the newest eval-results-<mode> artifact from a successful run of
# evals.yml on main into <dest>. Prints the source run id. Exits 0 even when no
# baseline exists yet (first run, or artifacts expired), so callers can carry on.
#
#   evals/fetch_baseline.sh live prev/live
#
# Why artifacts and not the Pages URL: Pages serves data/latest.json through a
# CDN with max-age=600 (query strings don't bust it), there is only one
# latest.json for both modes, and experiment deploys republish it. An artifact
# is pinned to the run that produced it.
set -euo pipefail
mode="$1"
dest="$2"
repo="${GITHUB_REPOSITORY:?}"
mkdir -p "$dest"
ids=$(gh run list --repo "$repo" --workflow evals.yml --branch main --status success --limit 30 \
  --json databaseId,event --jq '.[] | select(.event != "pull_request") | .databaseId')
for id in $ids; do
  [ "$id" = "${GITHUB_RUN_ID:-}" ] && continue
  if gh run download "$id" --repo "$repo" -n "eval-results-$mode" -D "$dest" >/dev/null 2>&1; then
    echo "baseline ($mode): artifact eval-results-$mode from run $id"
    exit 0
  fi
done
echo "baseline ($mode): none found in the last 30 successful main runs"

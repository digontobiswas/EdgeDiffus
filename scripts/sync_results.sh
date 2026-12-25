#!/bin/bash
# Push small result files from PARAM Shakti to the GitHub branch "results".
# LOGIN node only (compute nodes have no internet). Run by hand, or let
# `bash slurm/ed.sh watch 30 --sync` call it every 30 minutes.
#
# Results live on their own branch, in a separate clone ($EDGEDIFFUS_WORK/results_git),
# so pushing results never touches the code checkout that running jobs use, and
# code (main) and results never conflict. On the laptop:
#   git clone -b results <repo url> EdgeDiffus-results     (once)
#   git -C EdgeDiffus-results pull                         (each time)
# Written for the cluster's old git (no `git -C`, no worktrees).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source setup/env.sh
REPO="$(pwd)"
URL="$(git config --get remote.origin.url)"
WT="$EDGEDIFFUS_WORK/results_git"

# Metrics and logs are unpublished: refuse to push if anyone can see the repository.
SLUG="$(printf '%s' "$URL" | sed -E 's#^(git@[^:]+:|ssh://[^/]+/|https?://[^/]+/)##; s#\.git$##')"
CODE="$(curl -s -o /dev/null -m 20 -w '%{http_code}' "https://api.github.com/repos/$SLUG" || true)"
if [ "$CODE" = "200" ] && [ "${ALLOW_PUBLIC_RESULTS:-0}" != "1" ]; then
    echo "REFUSED: github.com/$SLUG is PUBLIC, so results and logs would be public too."
    echo "Make it private (Settings > General > Danger Zone), or set ALLOW_PUBLIC_RESULTS=1."
    exit 1
fi

if [ ! -d "$WT/.git" ]; then
    if git ls-remote --exit-code --heads "$URL" results >/dev/null 2>&1; then
        git clone -q --branch results --single-branch "$URL" "$WT"
    else
        mkdir -p "$WT"
        ( cd "$WT" && git init -q && git remote add origin "$URL" && git symbolic-ref HEAD refs/heads/results )
    fi
fi
NAME="$(git config --get user.name || echo "$USER")"
EMAIL="$(git config --get user.email || echo "$USER@paramshakti")"

python3 "$REPO/scripts/collect_results.py" "$WT"

cd "$WT"
git config user.name "$NAME"
git config user.email "$EMAIL"
git add -A .
if [ -n "$(git status --porcelain)" ]; then
    git commit -q -m "results $(date '+%F %H:%M') ($(hostname -s))"
else
    echo "no new results"
fi
if git ls-remote --exit-code --heads origin results >/dev/null 2>&1; then
    git pull -q --rebase origin results
fi
if git rev-parse --verify -q HEAD >/dev/null; then
    git push -q origin HEAD:refs/heads/results
    echo "pushed results ($(git rev-parse --short HEAD)) to branch 'results'"
fi

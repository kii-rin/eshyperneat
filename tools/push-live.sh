#!/usr/bin/env bash
# Push a live snapshot to the 'live' branch as <name>.json, so the page can show progress while GitHub trains.
# Usage (inside the repo checkout): tools/push-live.sh <file>    (named after the method inside the file)
set -u
f="$1"
[ -f "$f" ] || exit 0
name=$(node -e "process.stdout.write(require(require('path').resolve('$f')).method)" 2>/dev/null) || exit 0
for i in 1 2 3 4 5; do
  dir=$(mktemp -d); ok=""
  if git fetch -q --depth 1 origin live 2>/dev/null; then
    git worktree add -q -f --detach "$dir" FETCH_HEAD
  else # first time: an empty branch
    git worktree add -q -f --detach "$dir" HEAD && (cd "$dir" && git checkout -q --orphan fresh && git rm -rqf . >/dev/null)
  fi
  cp "$f" "$dir/$name.json"
  if (cd "$dir" && git add "$name.json" && git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" commit -qm "live: $name" && git push -q origin HEAD:refs/heads/live); then ok=1; fi
  git worktree remove -f "$dir"; rm -rf "$dir"
  [ -n "$ok" ] && exit 0
  sleep $((RANDOM % 6 + 2))
done
echo "could not push live snapshot" >&2

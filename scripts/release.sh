#!/usr/bin/env bash
# Gitflow release in one command:  scripts/release.sh 0.11.5
# release branch -> bump version -> PR into main -> wait for CI -> merge -> tag -> back-merge -> clean up
set -euo pipefail
v="${1:?usage: scripts/release.sh X.Y.Z}"

git checkout develop && git pull
git checkout -b "release/$v"
sed -i "s/^version = \".*\"/version = \"$v\"/" pyproject.toml
uv lock -q                                          # the lock file records the project version
git commit -am "Release $v"
git push -u origin "release/$v"

gh pr create --base main --head "release/$v" --title "Release $v" --body "Release $v"
sleep 30
gh pr checks "release/$v" --watch                   # stops here if any check fails
gh pr merge "release/$v" --merge

git checkout main && git pull
git tag -a "v$v" -m "v$v" && git push origin "v$v"  # triggers the image build
git checkout develop && git merge main && git push
git push origin --delete "release/$v" && git branch -d "release/$v"
echo "released v$v"

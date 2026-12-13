#!/usr/bin/env bash
# Gitflow release in one command:  scripts/release.sh 0.11.5
# release branch -> bump version -> PR into main -> wait for CI -> merge -> tag -> back-merge -> clean up
set -euo pipefail
v="${1:?usage: scripts/release.sh 0.11.5}"

# fail fast, before anything is changed
[[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 0.11.5, got '$v'"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree not clean: commit or stash first"; exit 1; }
git fetch -q --tags
! git rev-parse -q --verify "refs/tags/v$v" >/dev/null || { echo "v$v is already released"; exit 1; }

git checkout develop && git pull
git checkout -b "release/$v"
sed -i "s/^version = \".*\"/version = \"$v\"/" pyproject.toml
sed -i -E "s/^version: [^ ]+/version: $v/; s/^appVersion: \"[^\"]*\"/appVersion: \"$v\"/" deploy/chart/Chart.yaml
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

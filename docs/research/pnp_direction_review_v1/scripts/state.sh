set -euo pipefail
export GIT_OPTIONAL_LOCKS=0
repo=../SceneCoverage
git -C "$repo" worktree list --porcelain |awk '/^worktree/{print $2}'|while read d;do echo "$d";git -C "$d" status -sb;done

#!/bin/sh
# Check that the patches apply to their pinned llama.cpp commits.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
p=$repo/patches
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
git init -q
git remote add origin https://github.com/ggml-org/llama.cpp.git
git fetch -q --depth 1 origin 4fd791031e645eb8627aeac5fcc720a0826fe276
git fetch -q --depth 1 origin refs/tags/b13605:refs/tags/b13605

# Apply each patch in order to the index only; no working tree is needed.
apply_on() {
    base=$1
    shift
    echo "base $base: $*"
    git read-tree "$base"
    for n in "$@"; do
        git apply --cached "$p"/$n*.patch
    done
}

apply_on 4fd791031e645eb8627aeac5fcc720a0826fe276 0001 0002 0003 0004
apply_on b13605 0005 0006 0007
apply_on b13605 0010 0006
apply_on b13605 optional/0008
echo OK

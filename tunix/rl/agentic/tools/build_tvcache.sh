#!/bin/sh
# Build the pinned server in a disposable checkout, leaving upstream untouched.
set -eu
here=$(dirname "$0")
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/abhivijay96/tvcache-rust.git "$(cat "$here/tvcache.rev")"
git -C "$src" checkout -q --detach FETCH_HEAD
git -C "$src" apply < "$here/tvcache.patch"
cargo install --locked --path "$src" --root "$1" --bin tvcache

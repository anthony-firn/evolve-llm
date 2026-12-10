#!/usr/bin/env bash
# Install the prebuilt wasm-bindgen CLI that matches the wasm-bindgen crate in Cargo.lock.
# The release tarball is checked against a pinned SHA-256 before it is unpacked.
# To bump wasm-bindgen: add the new version and the hash from its release page to SUMS.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(grep -A1 '^name = "wasm-bindgen"$' Cargo.lock | sed -n 's/^version = "\(.*\)"/\1/p')
declare -A SUMS=(
  [0.2.130]=9687f3bb551b9f66f37ed32a40d7913a00f7962db653054e56857bc306c3227f
)
want=${SUMS[$version]:-}
[ -n "$want" ] || { echo "no pinned SHA-256 for wasm-bindgen $version in tools/install_wasm_bindgen.sh" >&2; exit 1; }
name=wasm-bindgen-$version-x86_64-unknown-linux-musl
dir=${RUNNER_TEMP:-/tmp}/wbg-$version
mkdir -p "$dir" "$HOME/.local/bin"
curl -fsSL --retry 3 -o "$dir/$name.tar.gz" "https://github.com/wasm-bindgen/wasm-bindgen/releases/download/$version/$name.tar.gz"
echo "$want  $dir/$name.tar.gz" | sha256sum -c -
tar -xzf "$dir/$name.tar.gz" -C "$dir"
install -m 755 "$dir/$name/wasm-bindgen" "$HOME/.local/bin/wasm-bindgen"
[ -z "${GITHUB_PATH:-}" ] || echo "$HOME/.local/bin" >> "$GITHUB_PATH"
"$HOME/.local/bin/wasm-bindgen" --version

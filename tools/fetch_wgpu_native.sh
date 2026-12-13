#!/usr/bin/env bash
# Download the pinned wgpu-native release (the WebGPU runtime for the WGSL backend) into
# third_party/wgpu-native/, verifying its SHA-256. Run once before configuring; CMake finds it there.
#
#   tools/fetch_wgpu_native.sh
#
# To upgrade: change VERSION and SHA256 (from the release's asset digest on GitHub) and re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=v29.0.1.1
ASSET=wgpu-macos-aarch64-release.zip
SHA256=a5797a37b1adf720bcd5dcffb291edbbd5b7b14be0a3874c28e6393a655a7a3e
DEST=third_party/wgpu-native
if [[ -f "$DEST/VERSION" && "$(cat "$DEST/VERSION")" == "$VERSION" ]]; then
  echo "wgpu-native $VERSION already in $DEST"
  exit 0
fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -fsSL -o "$TMP/$ASSET" "https://github.com/gfx-rs/wgpu-native/releases/download/$VERSION/$ASSET"
echo "$SHA256  $TMP/$ASSET" | shasum -a 256 -c -
rm -rf "$DEST"
mkdir -p "$DEST"
unzip -q "$TMP/$ASSET" -d "$DEST"
echo "$VERSION" > "$DEST/VERSION"
echo "wgpu-native $VERSION installed in $DEST"

#!/usr/bin/env bash
# Build a release binary for TARGET and package it into OUT:
#   clusfer-<target>.tar.gz (or .zip on Windows), plus .deb and .rpm for Linux targets,
#   each with a .sha256 file.
#   ./scripts/package.sh x86_64-unknown-linux-musl dist
# Linux targets are cross-compiled with cargo-zigbuild; others use plain cargo.
set -euo pipefail

target="${1:?usage: $0 TARGET OUTDIR}"
out="${2:?usage: $0 TARGET OUTDIR}"
mkdir -p "$out"

case "$target" in
  *-linux-*) cargo zigbuild --release --locked -p clusfer --target "$target" ;;
  *) cargo build --release --locked -p clusfer --target "$target" ;;
esac

bin="target/$target/release/clusfer"
[ -f "$bin.exe" ] && bin="$bin.exe"
# Archives carry no version, so releases/latest/download/<name> always finds the newest.
stage="$(mktemp -d)/clusfer-$target"
mkdir -p "$stage"
cp "$bin" README.md LICENSE "$stage/"

sha() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi
}

case "$target" in
  *-windows-*)
    archive="$out/clusfer-$target.zip"
    (cd "$(dirname "$stage")" && 7z a -tzip -bso0 "$OLDPWD/$archive" "$(basename "$stage")")
    ;;
  *)
    archive="$out/clusfer-$target.tar.gz"
    tar -czf "$archive" -C "$(dirname "$stage")" "$(basename "$stage")"
    ;;
esac
(cd "$out" && sha "$(basename "$archive")" > "$(basename "$archive").sha256")

case "$target" in
  *-linux-*)
    cargo deb -p clusfer --no-build --no-strip --target "$target" --output "$out/"
    cargo generate-rpm -p crates/clusfer --target "$target" -o "$out/"
    for f in "$out"/*.deb "$out"/*.rpm; do
      (cd "$out" && sha "$(basename "$f")" > "$(basename "$f").sha256")
    done
    ;;
esac
ls -l "$out"

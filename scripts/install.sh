#!/bin/sh
# Installs the newest clusfer release binary.
#   curl -fsSL https://raw.githubusercontent.com/wankdanker/clusfer/main/scripts/install.sh | sh
# Environment: CLUSFER_VERSION (a tag such as v0.10.0; default the newest release),
# CLUSFER_INSTALL_DIR (default /usr/local/bin, or ~/.local/bin when that is not writable).
set -eu

repo=wankdanker/clusfer
version=${CLUSFER_VERSION:-latest}

case "$(uname -s)" in
  Linux) os=unknown-linux-musl ;;
  Darwin) os=apple-darwin ;;
  *) echo "install.sh: unsupported OS $(uname -s); see https://github.com/$repo/releases" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64 ;;
  aarch64 | arm64) arch=aarch64 ;;
  *) echo "install.sh: unsupported CPU $(uname -m)" >&2; exit 1 ;;
esac
name="clusfer-$arch-$os"

if [ "$version" = latest ]; then
  url="https://github.com/$repo/releases/latest/download/$name.tar.gz"
else
  url="https://github.com/$repo/releases/download/$version/$name.tar.gz"
fi

dir=${CLUSFER_INSTALL_DIR:-}
if [ -z "$dir" ]; then
  if [ -w /usr/local/bin ]; then dir=/usr/local/bin; else dir="$HOME/.local/bin"; fi
fi
mkdir -p "$dir"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "downloading $url"
curl -fsSL "$url" | tar -xz -C "$tmp"
install -m 0755 "$tmp/$name/clusfer" "$dir/clusfer"
echo "installed $dir/clusfer ($("$dir/clusfer" --version 2>/dev/null || echo "$version"))"
case ":$PATH:" in *":$dir:"*) ;; *) echo "note: $dir is not on PATH" >&2 ;; esac

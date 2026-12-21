#!/usr/bin/env bash
# Install Amber Studio for the current user and create the desktop launcher.
#
#   scripts/install-linux.sh [PREFIX]
#
# PREFIX defaults to ~/.local (binary in PREFIX/bin). On a shared server, point
# it at a shared folder, e.g. /storage/scratch.space/envs/amber-studio, and run
# `PREFIX/bin/amber-studio --create-launcher` once per user.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix="${1:-$HOME/.local}"

if [[ ! -x "$here/target/release/amber-studio" ]]; then
    echo "Building Amber Studio (release)…"
    (cd "$here" && cargo build --release --bin amber-studio)
fi

mkdir -p "$prefix/bin"
install -m 755 "$here/target/release/amber-studio" "$prefix/bin/amber-studio"
echo "Installed $prefix/bin/amber-studio"

# GPU check: Amber Studio renders through Vulkan (it repairs a broken NVIDIA
# Vulkan driver manifest by itself). vglrun is not needed: wgpu's OpenGL path
# cannot render the volume on GL 3.3 contexts such as VirtualGL's.
"$prefix/bin/amber-studio" --list-gpus || true

"$prefix/bin/amber-studio" --create-launcher
echo "Done. Start Amber Studio from the applications menu or the desktop icon."

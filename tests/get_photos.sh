#!/bin/sh
# The 24 Kodak test photos (lossless, released for unrestricted use), pinned.
cd "$(dirname "$0")" && [ -d photos ] && exit 0
git clone -q --depth 1 https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite .kodak &&
[ "$(git -C .kodak rev-parse HEAD)" = dd2e1105fe8d9afe1120cd7e4c0e5e41f509a81b ] &&
mv .kodak/PhotoCD_PCD0992 photos && rm -rf .kodak

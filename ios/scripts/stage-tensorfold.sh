#!/bin/bash
# Stage TensorFold's Qwen4 engine (libtfqwen4.a) for TensorFoldProvider. Never installs anything.
#   TENSORFOLD_REPO  a TensorFold checkout on a branch with tf_qwen4_complete (jasontitus/tensorfold,
#                    branch claude/vibrant-brown-syo1wt), with the Zig its build.zig asks for on PATH.
# usage: TENSORFOLD_REPO=~/src/tensorfold ios/scripts/stage-tensorfold.sh     (then: cd ios && xcodegen generate)
#        ios/scripts/stage-tensorfold.sh --remove                            (unstage: the app builds without it)
set -euo pipefail
dest=$(cd "$(dirname "$0")/../TensorFold" && pwd)
if [ "${1:-}" = --remove ]; then
  rm -f "$dest/libtfqwen4.a" "$dest/tfqwen4.h" "$dest/Staged.xcconfig"
  echo "TensorFold unstaged"
  exit 0
fi
repo=${TENSORFOLD_REPO:?set TENSORFOLD_REPO to a TensorFold checkout}
[ -f "$repo/zig/qwen4_app_lib.zig" ] || { echo "not a TensorFold checkout: $repo" >&2; exit 1; }
grep -q tf_qwen4_complete "$repo/tools/ios/tfqwen4.h" ||
  { echo "$repo has no tf_qwen4_complete: check out branch claude/vibrant-brown-syo1wt" >&2; exit 1; }
# Zig 0.17.0's std.Io.Threaded does not compile for iOS unpatched: TensorFold's script makes a patched lib dir.
zig_lib=$repo/zig-out/zig-lib-ios
sh "$repo/tools/ios/zig_lib_ios.sh" "$(zig env | sed -n 's/.*\.lib_dir = "\(.*\)",/\1/p')" "$zig_lib" >/dev/null
(cd "$repo" && zig build qwen4-app-lib -Dios-zig-lib="$zig_lib")
# TensorFoldProvider is written against this API: a changed header (say, the stats layout) needs the provider and
# its test updated first, or the app reads the engine's structs wrong.
pinned=$(cd "$(dirname "$0")/../../tools/tensorfold-provider" && pwd)/Sources/TFEngineFake/include/tfqwen4.h
cmp -s "$repo/zig-out/ios/tfqwen4.h" "$pinned" ||
  { echo "the engine's tfqwen4.h differs from $pinned: update TensorFoldProvider and that copy first" >&2; exit 1; }
cp "$repo/zig-out/ios/libtfqwen4.a" "$repo/zig-out/ios/tfqwen4.h" "$dest/"
cat > "$dest/Staged.xcconfig" <<'XC'
// Written by ios/scripts/stage-tensorfold.sh (git-ignored). Device builds only: libtfqwen4.a is aarch64-ios.
SWIFT_ACTIVE_COMPILATION_CONDITIONS[sdk=iphoneos*] = $(inherited) MCPZIM_TENSORFOLD
LIBRARY_SEARCH_PATHS[sdk=iphoneos*] = $(inherited) $(PROJECT_DIR)/TensorFold
OTHER_LDFLAGS[sdk=iphoneos*] = $(inherited) -ltfqwen4 -framework Metal
XC
echo "staged TensorFold $(git -C "$repo" rev-parse --short HEAD) into $dest"

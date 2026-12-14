#!/bin/bash
# Differential fuzzing: random kernels, each run by plgpu on the GPU and by plain C++ on the host, must match exactly.
#
#   tools/fuzz/run.sh <kind> <seed> [count] [variant]
#
# kind:    tiles  (1-D tiles: arithmetic, masks, reductions, scans, sorts, loops; gen.py)
#          blocks (2-D tiles: staged blocks, dot, row reductions; gen_blocks.py)
#          memory (atomics, shared arrays, bf16, elementwise kernels; gen_memory.py)
# variant: all (default: Metal, WebGPU, OpenCL and the CUDA emulator), webgpu-plain (WebGPU without subgroups),
#          metal-checked (out-of-bounds checks), metal-safe (Metal's safe math), half (memory only: half buffers on
#          Metal, OpenCL and CUDA)
#
# Many seeds at once:  seq 1 40 | xargs -P 6 -I{} tools/fuzz/run.sh tiles {} 20
# Output goes to build/fuzz/: <kind>-<seed>.inc (the kernels), .log (the compiler), .txt (the run). A seed reproduces
# its kernels exactly. Checking the fuzzer itself: plant a bug in a copy of include/ and pass it as PLGPU_INCLUDE.
set -u
kind=$1 seed=$2 count=${3:-16} variant=${4:-all}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
include=${PLGPU_INCLUDE:-$root/include}
wgpu=$root/third_party/wgpu-native
out=$root/build/fuzz
mkdir -p "$out"

case $kind in
    tiles) gen=gen.py driver=fuzz.cpp ;;
    blocks) gen=gen_blocks.py driver=fuzz_blocks.cpp ;;
    memory) gen=gen_memory.py driver=fuzz.cpp ;;
    *) echo "unknown kind: $kind" >&2; exit 2 ;;
esac
flags=()
case $variant in
    all) ;;
    webgpu-plain) flags=(-DFUZZ_WEBGPU_PLAIN) ;;
    metal-checked) flags=(-DFUZZ_METAL_CHECKED) ;;
    metal-safe) flags=(-DFUZZ_METAL_SAFE) ;;
    half) [ "$kind" = memory ] || { echo "half needs kind memory" >&2; exit 2; }; flags=(-DFUZZ_HALF); export FUZZ_HALF=1 ;;
    *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
[ -f "$wgpu/lib/libwgpu_native.dylib" ] || { echo "run tools/fetch_wgpu_native.sh first" >&2; exit 2; }

name=$kind-$variant-$seed
python3 "$here/$gen" "$seed" "$count" "$out/$name.inc" || exit 1
# Random kernels compare values in ways clang flags as tautological; the emulator's PTX step builds with -Werror.
clang=$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v /usr/local/opt/llvm/bin/clang++ || true)
wrapper=$out/clang-wrapper.sh
if [ -n "$clang" ] && [ ! -x "$wrapper" ]; then
    printf '#!/bin/bash\nexec %s "$@" -Wno-tautological-compare\n' "$clang" > "$wrapper.$$" && chmod +x "$wrapper.$$" &&
        mv "$wrapper.$$" "$wrapper"
fi
# -fwrapv: the host twin's signed arithmetic wraps like the GPU's.
g++-16 -w -std=c++26 -freflection -fwrapv -O1 ${flags[@]+"${flags[@]}"} -DFUZZ="\"$out/$name.inc\"" \
    -I"$include" -I"$root" -I"$root/tests" -I"$wgpu/include" -DCL_SILENCE_DEPRECATION \
    -DPLGPU_CUDA_EMU_CXX="\"$(command -v g++-16)\"" -DPLGPU_CUDA_EMU_DIR="\"$root/tests/cuda_emu\"" \
    -DPLGPU_CUDA_CLANG="\"${clang:+$wrapper}\"" \
    "$here/$driver" -o "$out/$name" "$wgpu/lib/libwgpu_native.dylib" -Wl,-rpath,"$wgpu/lib" \
    -framework Metal -framework Foundation -lobjc -framework OpenCL > "$out/$name.log" 2>&1 ||
    { echo "seed $seed: compile failed (see $out/$name.log)"; grep -m4 "error" "$out/$name.log" | cut -c1-300; exit 1; }
"$out/$name" > "$out/$name.txt" 2>&1
status=$?
echo "$kind $variant seed $seed: $(tail -1 "$out/$name.txt")"
grep -E "MISMATCH|FAIL" "$out/$name.txt" | head -8 | cut -c1-300
exit $status

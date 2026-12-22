#!/bin/bash
# Differential fuzzing: random kernels, each run by plgpu on the GPU and by plain C++ on the host, must match exactly.
#
#   tools/fuzz/run.sh <kind> <seed> [count] [variant]
#
# kind:    tiles  (1-D tiles: arithmetic, masks, reductions, scans, sorts, loops; gen.py)
#          blocks (2-D tiles: staged blocks, dot, row reductions; gen_blocks.py)
#          memory (atomics, shared arrays, bf16, elementwise kernels; gen_memory.py)
#          math   (functions of tensors, plgpu/tensor.hpp; gen_math.py)
# variant: all (default: Metal, WebGPU, OpenCL and the CUDA emulator on a Mac; CUDA on Linux),
#          webgpu-plain (WebGPU without subgroups), metal-checked (out-of-bounds checks), metal-safe (Metal's safe
#          math), half (memory only: half buffers on Metal, OpenCL and CUDA)
#
# PLGPU_FUZZ_STEP=build only compiles, and =run only runs what it built.
# PLGPU_FUZZ_OUT replaces build/fuzz/.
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
out=${PLGPU_FUZZ_OUT:-$root/build/fuzz}
step=${PLGPU_FUZZ_STEP:-all}
mkdir -p "$out"

case $kind in
    tiles) gen=gen.py driver=fuzz.cpp ;;
    blocks) gen=gen_blocks.py driver=fuzz_blocks.cpp ;;
    memory) gen=gen_memory.py driver=fuzz.cpp ;;
    math) gen=gen_math.py driver=fuzz_math.cpp ;;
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
name=$kind-$variant-$seed
if [ "$step" != run ]; then
    if [ "$(uname)" = Darwin ]; then
        [ -f "$wgpu/lib/libwgpu_native.dylib" ] || { echo "run tools/fetch_wgpu_native.sh first" >&2; exit 2; }
        # Random kernels compare values in ways clang flags as tautological; the emulator's PTX step builds with -Werror.
        clang=$(command -v /opt/homebrew/opt/llvm/bin/clang++ || command -v /usr/local/opt/llvm/bin/clang++ || true)
        wrapper=$out/clang-wrapper.sh
        if [ -n "$clang" ] && [ ! -x "$wrapper" ]; then
            printf '#!/bin/bash\nexec %s "$@" -Wno-tautological-compare\n' "$clang" > "$wrapper.$$" &&
                chmod +x "$wrapper.$$" && mv "$wrapper.$$" "$wrapper"
        fi
        runtimes=(-DPLGPU_HAVE_METAL -DPLGPU_HAVE_WEBGPU -DPLGPU_HAVE_OPENCL -DCL_SILENCE_DEPRECATION
            -DPLGPU_CUDA_EMU_CXX="\"$(command -v g++-16)\"" -DPLGPU_CUDA_EMU_DIR="\"$root/tests/cuda_emu\""
            -DPLGPU_CUDA_CLANG="\"${clang:+$wrapper}\"" -I"$wgpu/include"
            "$wgpu/lib/libwgpu_native.dylib" -Wl,-rpath,"$wgpu/lib"
            -framework Metal -framework Foundation -lobjc -framework OpenCL)
    else
        # shellcheck disable=SC2206  # several flags
        runtimes=(-DPLGPU_HAVE_CUDA ${PLGPU_CUDA_FLAGS:?the flags that find and link cuda.h, nvrtc.h and their libraries})
    fi
    python3 "$here/$gen" "$seed" "$count" "$out/$name.inc" || exit 1
    # -fwrapv: the host twin's signed arithmetic wraps like the GPU's.
    g++-16 -w -std=c++26 -freflection -fwrapv -O1 ${flags[@]+"${flags[@]}"} -DFUZZ="\"$out/$name.inc\"" \
        -I"$include" -I"$root" -I"$root/tests" "$here/$driver" -o "$out/$name" "${runtimes[@]}" \
        > "$out/$name.log" 2>&1 ||
        { echo "seed $seed: compile failed (see $out/$name.log)"; grep -m4 "error" "$out/$name.log" | cut -c1-300; exit 1; }
fi
[ "$step" = build ] && exit 0
"$out/$name" > "$out/$name.txt" 2>&1
status=$?
echo "$kind $variant seed $seed: $(tail -1 "$out/$name.txt")"
grep -E "MISMATCH|FAIL" "$out/$name.txt" | head -8 | cut -c1-300
exit $status

#!/usr/bin/env bash
# Measure what plgpu's compile-time tracing + emitting costs the C++ compiler.
#
#   tools/compile_cost.sh [runs]     (default 5 runs; reports the median wall-clock seconds of `g++ -c`)
#
# Uses the same flags as the CMake RelWithDebInfo build. Prints:
#   - silu_mul.cpp with vs. without compile<>(): the cost of one compile<>();
#   - chain.cpp at several sizes: build cost per emitted line.
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-5}
CXX=${CXX:-g++-16}
FLAGS=(-Iinclude -O2 -g -DNDEBUG -std=c++26 -arch arm64 -freflection)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

median_seconds() {  # median_seconds <label> <compiler args...>
  local label=$1; shift
  local times=()
  for _ in $(seq "$RUNS"); do
    local t0 t1
    t0=$(python3 -c 'import time; print(time.perf_counter())')
    if ! "$CXX" "${FLAGS[@]}" "$@" -c -o "$OUT/x.o" 2> "$OUT/err.txt"; then
      printf '%-40s FAILED: %s\n' "$label" "$(grep -m1 -o 'error: .*' "$OUT/err.txt" | cut -c1-110)"
      return 0
    fi
    t1=$(python3 -c 'import time; print(time.perf_counter())')
    times+=("$(python3 -c "print($t1 - $t0)")")
  done
  local med
  med=$(printf '%s\n' "${times[@]}" | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
  printf '%-40s median %.3f s   (runs: %s)\n' "$label" "$med" "$(printf '%.2f ' "${times[@]}")"
}

echo "compiler: $("$CXX" --version | head -1); $RUNS runs each"
median_seconds "silu_mul.cpp without compile<>()" -DPLGPU_COMPILE=0 bench/compile_cost/silu_mul.cpp
median_seconds "silu_mul.cpp with compile<>()" -DPLGPU_COMPILE=1 bench/compile_cost/silu_mul.cpp
# Reflected host bindings on top of compile<>().
median_seconds "silu_mul hand-bound dispatch" -DPLGPU_TYPED=0 bench/compile_cost/silu_mul_typed.cpp
median_seconds "silu_mul typed load + dispatch" -DPLGPU_TYPED=1 bench/compile_cost/silu_mul_typed.cpp
# Program kernels with tiles, loops and reductions.
median_seconds "row kernels: none compiled" -DPLGPU_KERNEL=0 bench/compile_cost/row_kernels.cpp
median_seconds "row kernels: compile<rms_norm>" -DPLGPU_KERNEL=1 bench/compile_cost/row_kernels.cpp
median_seconds "row kernels: compile<softmax>" -DPLGPU_KERNEL=2 bench/compile_cost/row_kernels.cpp
# LayerNorm variants, and a checked emission.
for kv in "3 msl_layer_norm" "4 msl_layer_norm_v4" "5 msl_layer_norm_row" "6 msl_checked_layer_norm_row" \
          "7 wgsl_layer_norm" "8 wgsl_layer_norm_row"; do
  set -- $kv
  median_seconds "row kernels: $2" -DPLGPU_KERNEL=$1 bench/compile_cost/row_kernels.cpp
done
# Matmul kernels.
for kv in "0 none" "1 gemv_f32" "2 gemv_bf16" "3 gemv_q8" "4 gemv_q4" "5 gemm_32_32_32_128" "6 gemm_64_64_32_256"; do
  set -- $kv
  median_seconds "matmul: $2" -DPLGPU_KERNEL=$1 bench/compile_cost/matmul.cpp
done
# The same kernel through the MSL and WGSL emitters.
for kv in "0 none" "1 msl_rms_norm" "2 wgsl_rms_norm" "3 msl_gemv_q4" "4 wgsl_gemv_q4" "5 msl_gemm" "6 wgsl_gemm"; do
  set -- $kv
  median_seconds "backends: $2" -DPLGPU_BACKEND=$1 bench/compile_cost/backends.cpp
done
# The transformer block's kernels, and its whole kernel set per backend.
for kv in "0 none" "1 rope" "2 attention_scores" "3 causal_softmax_256" "4 add" "5 all_8_kernels_msl" "6 all_8_kernels_wgsl"; do
  set -- $kv
  median_seconds "block: $2" -DPLGPU_KERNEL=$1 bench/compile_cost/block_kernels.cpp
done
# The fused decode step's kernels.
for kv in "0 none" "1 msl_gemv_norm_q4" "2 wgsl_gemv_norm_q4" "3 msl_gemv_norm_swiglu_q4" "4 msl_decode_scores" \
          "5 wgsl_decode_scores" "6 msl_decode_values" "7 wgsl_decode_values" "8 all_6_q4_msl" "9 all_6_q4_wgsl"; do
  set -- $kv
  median_seconds "decode: $2" -DPLGPU_KERNEL=$1 bench/compile_cost/decode_kernels.cpp
done
# Flash attention, register-path vs. threadgroup-path conversions.
for kv in "0 none" "1 flash_registers_64_32_256" "2 flash_threadgroup_32_16_256" "3 flash_wgsl_64_16_256"; do
  set -- $kv
  median_seconds "flash: $2" -DPLGPU_KERNEL=$1 bench/compile_cost/flash_kernels.cpp
done
echo "emitted WGSL lines: $(for f in tests/golden/*.wgsl; do printf '%s=%s ' "$(basename "$f" .wgsl)" "$(wc -l < "$f" | tr -d ' ')"; done)"
echo "emitted MSL lines: $(for f in tests/golden/*.metal; do printf '%s=%s ' "$(basename "$f" .metal)" "$(wc -l < "$f" | tr -d ' ')"; done)"
# Build cost per emitted line. chain.cpp emits 2N + 2 lines. The ops limit is raised so every size builds;
# the default-limit run follows.
BIG=(-fconstexpr-ops-limit=4294967296)
for n in 0 49 149 499 1499; do
  median_seconds "chain, $((2 * n + 2)) lines" -DPLGPU_CHAIN_N=$n "${BIG[@]}" bench/compile_cost/chain.cpp
done
# 1000 lines must build under GCC's default -fconstexpr-ops-limit (2^25). About 1150 do: 29000 operations per line.
RUNS=1 median_seconds "chain, 1000 lines, default limit" -DPLGPU_CHAIN_N=499 bench/compile_cost/chain.cpp

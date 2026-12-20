#!/usr/bin/env bash
# Prompt and generation speed: plgpu vs. llama.cpp vs. MLX on this machine.
# Usage: [MODEL=llama-3.2-1b] tools/compare_engines.sh [rounds] [formats...]   (default: qwen3-0.6b; 3 rounds; q4 q8 bf16)
# Needs: build/default/llm, Homebrew llama.cpp (llama-bench), uv, and the weights in third_party/:
#   $MODEL/ (HF), $MODEL-gguf/$MODEL-{bf16,q8_0-pure,q4_0-pure}.gguf, $MODEL-mlx-q{4,8}/.
# Making the weights (once; for Llama: unsloth/Llama-3.2-1B-Instruct-GGUF's Llama-3.2-1B-Instruct-BF16.gguf):
#   brew install llama.cpp; mkdir -p third_party/qwen3-0.6b-gguf && cd third_party/qwen3-0.6b-gguf
#   curl -L -o qwen3-0.6b-bf16.gguf https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf
#   llama-quantize --pure qwen3-0.6b-bf16.gguf qwen3-0.6b-q8_0-pure.gguf Q8_0   (and Q4_0 into ...-q4_0-pure.gguf)
#   cd -; for b in 4 8; do uv run --with mlx-lm mlx_lm.convert --hf-path third_party/qwen3-0.6b \
#       --mlx-path third_party/qwen3-0.6b-mlx-q$b -q --q-bits $b --q-group-size 32; done
# Each engine: a prompt of as many tokens as plgpu's (~370, its chat format included), then 256 generated tokens. One warm-up round
# is run and discarded. Each engine also warms up inside its own process before timing: llama-bench and mlx_lm.benchmark
# do by default, plgpu with --warmup.
set -euo pipefail
pmset -g | grep -q 'lowpowermode *1' && echo "warning: macOS Low Power Mode is on; absolute numbers will be low" >&2
cd "$(dirname "$0")/.."
rounds=${1:-3}
shift || true
model=third_party/${MODEL:-qwen3-0.6b}
name=$(basename "$model")
formats=("$@")
[ ${#formats[@]} -eq 0 ] && formats=(q4 q8 bf16)

# plgpu's prompt: an essay request, so generation runs the full 256 tokens. llama-bench and mlx_lm.benchmark make their
# own prompts of the same length.
para="Bicycles changed how people moved through cities, how far workers could live from factories, and how women \
dressed and travelled. Early designs such as the draisine had no pedals; the penny-farthing raised the rider high above \
a huge front wheel; the safety bicycle with its chain drive and equal wheels made cycling practical for everyone."
prompt="$para $para $para $para $para Using the text above, write a long, detailed essay about bicycles, their \
inventors, and how they changed society."

gguf() { case $1 in q4) echo q4_0-pure ;; q8) echo q8_0-pure ;; bf16) echo bf16 ;; esac; }
mlx() { case $1 in bf16) echo "$model" ;; *) echo "$model-mlx-$1" ;; esac; }

run_round() {
    for f in "${formats[@]}"; do
        stats=$(./build/default/llm "$model" "$prompt" --tokens 256 --format "$f" --warmup 2>&1 >/dev/null | grep prompt:)
        echo "plgpu $f: $stats"
        n=$(awk '{print $2}' <<<"$stats")  # "prompt: N tokens, ..."
        echo "llama.cpp $f: $(llama-bench -m "$model-gguf/$name-$(gguf "$f").gguf" -p "$n" -n 256 -d "0,$n" -r 3 \
            -o csv 2>/dev/null | python3 -c 'import csv, sys
rows = [("pp%s" % r["n_prompt"] if r["n_gen"] == "0" else "tg%s" % r["n_gen"], r["n_depth"], float(r["avg_ts"]))
        for r in csv.DictReader(sys.stdin)]
print("  ".join("%s@d%s %.1f t/s" % row for row in rows))')"
        echo "mlx $f: $(uv run -q --with mlx-lm mlx_lm.benchmark --model "$(mlx "$f")" -p "$n" -g 256 -n 3 2>&1 \
            | grep -i "averages" | tail -1)"
    done
}

echo "== warm-up (discarded)"
run_round >/dev/null
for r in $(seq 1 "$rounds"); do
    echo "== round $r"
    run_round
done

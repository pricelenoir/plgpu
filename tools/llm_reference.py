#!/usr/bin/env python3
"""Hugging Face transformers' greedy output for Qwen3-0.6B or Llama 3.2 1B: the reference for examples/llm.

Run it with a throwaway environment, so nothing is installed into the repo or the system:
    uv run --with torch --with transformers tools/llm_reference.py <model dir> "prompt" [tokens] [--raw]

Prints the prompt's token ids (the same chat text as llm --ids: Qwen3 with thinking off, Llama without the system message
its template adds), the greedy output ids, and for each output token the gap between the top two logits, to judge whether a divergence is a near-tie.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw = "--raw" in sys.argv
    model_dir, prompt = args[0], args[1]
    tokens = int(args[2]) if len(args) > 2 else 32
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    if raw:
        text = prompt
    elif model.config.model_type == "llama":
        text = (f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n")
    else:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids  # adds Llama's <|begin_of_text|>
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=tokens, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    gen = out.sequences[0, ids.shape[1]:].tolist()
    gaps = []
    for s in out.scores:
        top = torch.topk(s[0].float(), 2).values
        gaps.append(float(top[0] - top[1]))
    print("prompt:", *ids[0].tolist())
    print("output:", *gen)
    print("gaps:", *(f"{g:.3f}" for g in gaps))
    print("text:", repr(tok.decode(gen)))


if __name__ == "__main__":
    main()

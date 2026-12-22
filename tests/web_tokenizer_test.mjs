// The browser demo's tokenizer against ids from Hugging Face's `tokenizers`. The real files are checked if they're there.
import { existsSync, readFileSync } from "node:fs";
import { Tokenizer } from "../examples/web/tokenizer.js";

const root = new URL("..", import.meta.url).pathname;
let failed = false;

function check(path, cases) {
  if (!existsSync(root + path)) return console.log(`skip ${path} isn't there`);
  const tokenizer = new Tokenizer(JSON.parse(readFileSync(root + path)));
  for (const [text, want] of cases) {
    const ids = tokenizer.encode(text);
    const bytes = Uint8Array.from(ids.flatMap((id) => [...tokenizer.bytes(id)]));
    const ok = ids.join() === want.join() && new TextDecoder().decode(bytes) === text;
    if (!ok) failed = true;
    console.log(ok ? "ok  " : "FAIL", path, JSON.stringify(text), ok ? "" : `got ${ids}`);
  }
}

check("tests/data/tiny_tokenizer.json", [
  ["hello  world   ", [259, 32, 262, 111, 114, 108, 100, 267, 32]],
  ["it's they're don'T", [105, 116, 264, 32, 116, 257, 121, 272, 32, 100, 111, 110, 39, 84]],
  ["hello!\n\nhello\n  hello", [259, 33, 268, 259, 10, 32, 32, 259]],
  ["a<|end|>hello<|end|>x!", [97, 281, 259, 282, 33]],
  ["\r\n \t x..", [13, 10, 32, 9, 32, 120, 280]],
  ["", []],
]);
check("third_party/qwen3-0.6b/tokenizer.json", [
  ["hello  world   ", [14990, 220, 1879, 262]],
  ["it's they're don'T", [275, 594, 807, 2299, 1513, 17323]],
  ["<|im_start|>user\nWhat is 123 + 456?<|im_end|>\n",
    [151644, 872, 198, 3838, 374, 220, 16, 17, 18, 488, 220, 19, 20, 21, 30, 151645, 198]],
  ["def f(x):\n    return x**2  # café", [750, 282, 2075, 982, 262, 470, 856, 334, 17, 220, 671, 51950]],
  ["你好，世界", [108386, 3837, 99489]],
]);
check("third_party/llama-3.2-1b/tokenizer.json", [
  ["it's they're don'T", [275, 596, 814, 2351, 1541, 17773]],
  ["<|start_header_id|>user<|end_header_id|>\n\nWhat is 123 + 4567?<|eot_id|>",
    [128006, 882, 128007, 271, 3923, 374, 220, 4513, 489, 220, 10961, 22, 30, 128009]],
  ["antidisestablishmentarianism", [519, 85342, 34500, 479, 8997, 2191]],
]);
process.exit(failed ? 1 : 0);

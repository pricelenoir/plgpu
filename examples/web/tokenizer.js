// Byte-level BPE from Hugging Face's tokenizer.json: the tokenizers of Qwen3 and Llama 3.

export class Tokenizer {
  constructor({ model, added_tokens, pre_tokenizer, normalizer }) {
    this.ids = new Map(Object.entries(model.vocab));
    this.ranks = new Map(model.merges.map((m, rank) => [typeof m === "string" ? m : m.join(" "), rank]));
    this.wholePieces = model.ignore_merges === true;
    this.normalize = normalizer?.type === "NFC";
    const split = pre_tokenizer?.pretokenizers?.find((step) => step.pattern?.Regex);
    if (!split) throw new Error("tokenizer.json has no split pattern");
    this.pieces = new RegExp(split.pattern.Regex, "gu");
    this.added = new Map(added_tokens.map((t) => [t.content, t.id]));
    // Longest first, so a match is never a prefix of a longer added token.
    const contents = [...this.added.keys()].sort((a, b) => b.length - a.length);
    const escaped = contents.map((s) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&"));
    this.addedPattern = contents.length > 0 ? new RegExp(`(${escaped.join("|")})`, "u") : /(?!)/;

    // GPT-2's bytes_to_unicode: printable bytes stand for themselves, the others for code points from 256 on.
    this.byteToChar = [];
    this.charToByte = new Map();
    let next = 256;
    for (let b = 0; b < 256; b++) {
      const printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
      const char = String.fromCodePoint(printable ? b : next++);
      this.byteToChar.push(char);
      this.charToByte.set(char, b);
    }
    this.tokens = [];
    for (const [token, id] of this.ids) this.tokens[id] = Uint8Array.from(token, (c) => this.charToByte.get(c) ?? 63);
    for (const [content, id] of this.added) this.tokens[id] = new TextEncoder().encode(content);
  }

  encode(text) {
    const ids = [];
    // Splitting on a pattern with a group keeps the matches, at the odd places.
    text.split(this.addedPattern).forEach((part, i) => {
      if (i % 2 === 1) return ids.push(this.added.get(part));
      const normal = this.normalize ? part.normalize("NFC") : part;
      for (const [piece] of normal.matchAll(this.pieces)) ids.push(...this.#bpe(piece));
    });
    return ids;
  }

  #bpe(piece) {
    let symbols = Array.from(new TextEncoder().encode(piece), (b) => this.byteToChar[b]);
    const whole = symbols.join("");
    if (this.wholePieces && this.ids.has(whole)) return [this.ids.get(whole)];
    while (symbols.length > 1) {
      const ranks = symbols.slice(1).map((s, i) => this.ranks.get(`${symbols[i]} ${s}`) ?? Infinity);
      const best = ranks.reduce((min, rank) => Math.min(min, rank), Infinity);
      if (best === Infinity) break;
      // Merge every occurrence of the best pair, left to right.
      const merged = [];
      for (let i = 0; i < symbols.length; i++) {
        merged.push(ranks[i] === best ? symbols[i] + symbols[++i] : symbols[i]);
      }
      symbols = merged;
    }
    return symbols.map((s) => this.ids.get(s)).filter((id) => id !== undefined);
  }

  // The bytes token `id` stands for. A character can span tokens: decode them with one streaming TextDecoder.
  bytes(id) {
    return this.tokens[id] ?? new Uint8Array(0);
  }
  decodeOne(id) {
    return new TextDecoder().decode(this.bytes(id));
  }
}

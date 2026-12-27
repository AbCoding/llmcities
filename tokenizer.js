// GPT-2's byte pair encoding. Both models use this vocabulary.

export const END = 50256                   // <|endoftext|>, the start of every context

const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

export class Tokenizer {
  static async load(url) {
    const r = await fetch(url)
    if (!r.ok) throw new Error(`could not load ${url} (${r.status})`)
    return new Tokenizer(await r.text())
  }

  constructor(merges) {
    // every byte is written as one printable character, the printable ones first
    const bytes = []
    for (const [a, b] of [[33, 126], [161, 172], [174, 255]]) for (let i = a; i <= b; i++) bytes.push(i)
    const chars = bytes.map(b => String.fromCharCode(b))
    for (let b = 0, n = 0; b < 256; b++) if (!bytes.includes(b)) { bytes.push(b); chars.push(String.fromCharCode(256 + n++)) }
    this.charOf = []
    this.byteOf = new Map()
    bytes.forEach((b, i) => { this.charOf[b] = chars[i]; this.byteOf.set(chars[i], b) })
    this.words = chars.slice()
    this.rank = new Map()
    for (const line of merges.split('\n').slice(1)) {
      if (!line.trim()) continue
      this.rank.set(line, this.rank.size)
      this.words.push(line.replace(' ', ''))
    }
    this.id = new Map(this.words.map((w, i) => [w, i]))
    this.words.push('')                    // the end of a text has no letters
  }

  encode(text) {
    const out = [], utf8 = new TextEncoder()
    for (const [piece] of text.matchAll(SPLIT)) {
      let parts = Array.from(utf8.encode(piece), b => this.charOf[b])
      while (parts.length > 1) {
        let best = Infinity, at = -1
        for (let i = 0; i + 1 < parts.length; i++) {
          const r = this.rank.get(parts[i] + ' ' + parts[i + 1])
          if (r < best) { best = r; at = i }
        }
        if (at < 0) break
        const [a, b] = [parts[at], parts[at + 1]], next = []
        for (let i = 0; i < parts.length; i++) {
          if (parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++ } else next.push(parts[i])
        }
        parts = next
      }
      for (const p of parts) out.push(this.id.get(p))
    }
    return out
  }

  decode(ids) {
    const bytes = []
    for (const i of ids) for (const c of this.words[i]) bytes.push(this.byteOf.get(c))
    return new TextDecoder().decode(new Uint8Array(bytes))
  }
}

// Packs a model from its authors' own file, the way export.py does it. The recipe
// says where in that file the numbers of every tensor are.

import { download, fetchWords } from './load.js'

const wrong = info => new Error(`The file of ${info.label} is not the one this page was made for.`)

export async function convert(base, info, progress) {
  const { source, vocab, dim, at: place, bytes, version } = info, raw = new Uint8Array(source.bytes)
  // only the stretches of the file that hold weights
  const parts = []
  for (const [from, count] of Object.values(source.recipe).flat().sort((a, b) => a[0] - b[0])) {
    const last = parts.at(-1), to = from + 4 * count
    if (last && from - last[1] < 1 << 18 && to - last[0] < 24 << 20) last[1] = Math.max(last[1], to)
    else parts.push([from, to])
  }
  const all = parts.reduce((n, [a, b]) => n + b - a, 0), got = parts.map(() => 0)
  const [{ order }] = await Promise.all([fetchWords(base, info), ...parts.map(async ([a, b], i) => {
    const part = await download(source.url, n => { got[i] = n; progress(got.reduce((x, y) => x + y) / all) }, { headers: { Range: `bytes=${a}-${b - 1}` } })
    if (part.length !== b - a) throw wrong(info)
    raw.set(part, a)
  })])
  const out = new Uint8Array(bytes)
  for (const [key, pieces] of Object.entries(source.recipe)) {
    let at = place[key] / 2
    const to = new Uint16Array(out.buffer)
    for (const [from, count, factor] of pieces) {
      const f = new Float32Array(raw.slice(from, from + 4 * count).buffer)       // a copy, because it may start anywhere
      if (key === 'wte') for (let w = 0; w < vocab; w++) half(f, order[w] * dim, to, at + w * dim, dim, factor)
      else half(f, 0, to, at, count, factor)
      at += count
    }
  }
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out)), b => b.toString(16).padStart(2, '0')).join('')
  if (hash !== version) throw wrong(info)
  return out
}

const single = new Float32Array(1), bits = new Uint32Array(single.buffer)

/** n 32-bit numbers times a factor, as 16-bit ones, rounded to the nearest and ties to even */
function half(from, a, to, b, n, factor) {
  for (let i = 0; i < n; i++) {
    single[0] = from[a + i] * factor
    const x = bits[0], sign = x >>> 16 & 0x8000, e = (x >>> 23 & 255) - 112
    let m = x & 0x7fffff, v
    if (e > 0) {
      v = e << 10 | m >>> 13
      const rest = m & 0x1fff
      if (rest > 0x1000 || rest === 0x1000 && v & 1) v++
    } else if (e < -10) v = 0
    else {                                 // too small for a full exponent
      m |= 0x800000
      const s = 14 - e, rest = m & (1 << s) - 1, tie = 1 << s - 1
      v = m >>> s
      if (rest > tie || rest === tie && v & 1) v++
    }
    to[b + i] = sign | v
  }
}

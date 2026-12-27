// Packs a model from its authors' own file, the way export.py does it. The recipe
// says where in that file the numbers of every tensor are.

export async function convert(info, start, progress) {
  const { source, vocab, dim, tensors, bytes, sha256 } = info
  const r = await fetch(source.url)
  if (!r.ok) throw new Error(`${new URL(source.url).host} did not send ${info.label} (${r.status}). Try again later, or choose the other model.`)
  const raw = new Uint8Array(source.bytes), reader = r.body.getReader()
  for (let n = 0;;) {
    const { value, done } = await reader.read()
    if (done) {
      if (n !== raw.length) throw new Error(`The download of ${info.label} is incomplete. Reload the page to try again.`)
      break
    }
    if (n + value.length > raw.length) throw new Error(`The file of ${info.label} is not the one this page was made for.`)
    raw.set(value, n)
    progress((n += value.length) / raw.length)
  }
  const out = new Uint8Array(bytes), order = new Uint16Array(start.buffer, 0, vocab)
  out.set(start)
  for (const [key, pieces] of Object.entries(source.recipe)) {
    let at = tensors[key][0] / 2
    const to = new Uint16Array(out.buffer)
    for (const [from, count, factor] of pieces) {
      const f = new Float32Array(raw.slice(from, from + 4 * count).buffer)       // a copy, because it may start anywhere
      if (key === 'wte') for (let w = 0; w < vocab; w++) half(f, order[w] * dim, to, at + w * dim, dim, factor)
      else half(f, 0, to, at, count, factor)
      at += count
    }
  }
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', out)), b => b.toString(16).padStart(2, '0')).join('')
  if (hash !== sha256) throw new Error(`The file of ${info.label} is not the one this page was made for.`)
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

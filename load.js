// Downloads. The browser keeps the weights, so that they are only fetched once.

import { convert } from './convert.js'

const CACHE = 'llm-cities'

/** what a model is made of */
export async function fetchInfo(base, name) {
  const r = await fetch(`${base}${name}.json`)
  if (!r.ok) throw new Error(`models/${name}.json is missing. Run: python web/export.py ${name}`)
  return r.json()
}

/** its words: which token is at each place of the tree, and what color it has */
export async function fetchWords(base, info) {
  const b = await unzip(await download(`${base}${info.name}.words.bin?${info.version.slice(0, 16)}`)), at = info.vocab * 2 + info.vocab * 2 % 4
  return { order: new Uint16Array(b.buffer, 0, info.vocab), color: new Float32Array(b.buffer, at) }
}

/** an opening city that was built beforehand, or null */
export async function fetchCity(base, info, i) {
  try { return (await unzip(await download(`${base}${info.name}.city${i}.bin?${info.version.slice(0, 16)}`))).buffer } catch { return null }
}

/** every tensor, in no particular order: put(key, how it is stored, the bytes it is in) */
export async function fetchWeights(base, info, progress, put) {
  const store = await globalThis.caches?.open(CACHE).catch(() => null)
  const address = f => new URL(`${base}${f}?${info.version.slice(0, 16)}`, location.href).href
  const keep = async (f, make) => {
    const hit = await store?.match(address(f))
    if (hit) return { bytes: new Uint8Array(await hit.arrayBuffer()), kept: true }
    const bytes = await make()
    store?.put(address(f), new Response(bytes)).catch(() => {})       // no room: download it again next time
    return { bytes }
  }
  let names
  if (info.source) {
    names = [`${info.name}.packed`]
    const { bytes } = await keep(names[0], () => convert(base, info, progress))
    for (const [key, size] of Object.entries(info.tensors)) put(key, { half: [info.at[key], size] }, bytes)
  } else {
    names = info.files.map(f => f.name)
    const got = info.files.map(() => 0)
    await Promise.all(info.files.map(async (f, i) => {
      const { bytes } = await keep(f.name, () => download(address(f.name), n => { got[i] = n; progress(got.reduce((a, b) => a + b) / info.download) }))
      const data = await unzip(bytes)
      for (const [key, t] of Object.entries(f.tensors)) put(key, t, data)
    }))
  }
  // forget older versions of this model
  const mine = new URL(`${base}${info.name}.`, location.href).href, now = names.map(address)
  for (const q of await store?.keys() ?? []) if (q.url.startsWith(mine) && !now.includes(q.url)) store.delete(q)
}

/** a file as bytes; got is called with how many there are so far */
export async function download(url, got = () => {}, options) {
  const r = await fetch(url, options), what = new URL(url, location.href)
  if (!r.ok) throw new Error(`${what.host} did not send ${what.pathname.split('/').pop()} (${r.status}). Reload the page to try again.`)
  const parts = [], reader = r.body.getReader()
  let n = 0
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    parts.push(value)
    got(n += value.length)
  }
  const out = new Uint8Array(n)
  n = 0
  for (const p of parts) { out.set(p, n); n += p.length }
  return out
}

async function unzip(bytes) {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
}

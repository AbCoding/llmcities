// From a model to a city: which texts to follow, and where every block goes.
// A port of grow() in gpt2.py and City in llm_cities.py.

import { BUCKETS, branches } from './model.js'

const BATCH = 128
const MAX_WORDS = 160                      // follow a text at most this far
const CELL = 2 ** -18                      // plots down to this much of the ground
const SLAB = .1                            // how far the ground reaches down
const HILLS = 64                           // a rough height map, to place the camera

/** the texts after one context, followed further and further */
export class Texts {
  constructor(model, context) {
    this.model = model
    this.context = context                 // words are places in the tree here
    this.n = 0                             // slot -> its last word, the text before it, its length, its share of the ground
    this.word = []; this.before = []; this.length = []; this.share = []; this.next = []
    this.eps = Infinity
    model.reserve(context.length + 256)
    context.forEach((w, i) => this.add(w, i - 1, 0))
    this.root = context.length - 1
    this.share[this.root] = 1
  }

  get count() { return this.n - this.root }

  add(word, before, share) {
    this.word.push(word); this.before.push(before); this.share.push(share); this.next.push(null)
    this.length.push(before < 0 ? 1 : this.length[before] + 1)
    return this.n++
  }

  row(slot) {
    const past = new Uint32Array(this.length[slot])
    for (let s = slot, i = past.length; s >= 0; s = this.before[s]) past[--i] = s
    return { word: this.word[slot], slot, share: this.share[slot], past }
  }

  async read(slots) {
    this.model.reserve(this.n)
    const waiting = []
    for (let i = 0; i < slots.length; i += BATCH) {
      const some = slots.slice(i, i + BATCH)
      waiting.push(this.model.read(some.map(s => this.row(s))).then(next => next.forEach((x, k) => { this.next[some[k]] = x })))
      if (waiting.length > 2) await waiting[waiting.length - 3]        // leave the GPU some air for the picture
    }
    await Promise.all(waiting)
  }

  /** follow every text with at least eps of the ground; stops early if current() says so */
  async grow(eps, current = () => true) {
    const { info, most } = this.model, end = Math.min(this.context.length + MAX_WORDS, info.block)
    if (this.eps === Infinity) {
      for (let i = 0; i < this.root; i += BATCH) {
        await this.model.read(Array.from({ length: Math.min(BATCH, this.root - i) }, (_, k) => this.row(i + k)))
      }
      await this.read([this.root])
    }
    let front = []
    for (let s = this.root; s < this.n; s++) front.push(s)
    while (front.length && current()) {
      const fresh = []
      for (const s of front) {
        const x = this.next[s]
        if (this.length[s] >= end) continue
        for (let k = 0; k < x.p.length; k++) {
          const share = this.share[s] * x.p[k], w = x.word[k]
          if (share < eps || w === info.end || x.kids?.has(w)) continue
          if (this.n >= most) break
          const slot = this.add(w, s, share)
          ;(x.kids ??= new Map()).set(w, slot)
          fresh.push(slot)
        }
      }
      await this.read(fresh)
      front = fresh
    }
    this.eps = eps
  }
}

class List {
  constructor(Type, n = 1 << 16) { this.a = new Type(n); this.n = 0 }
  push(v) {
    if (this.n === this.a.length) { const b = new this.a.constructor(2 * this.n); b.set(this.a); this.a = b }
    this.a[this.n++] = v
  }
  done() { return this.a.slice(0, this.n) }
}

/**
 * The blocks above a context. Word 0 is the ground; word w stands on word par[w],
 * from bot[w] to top[w], on the plot rect[w], in units of the ground, which is
 * wide by 1 / wide. cells are the plots seen from above, on a unit square.
 */
export function city(texts, wide = 1) {
  const { vocab: V } = texts.model.info, cut = texts.cut ??= branches(V)
  const par = new List(Int32Array), tok = new List(Int32Array), bot = new List(Float64Array), top = new List(Float64Array), area = new List(Float64Array)
  const deep = new List(Uint16Array), rect = new List(Float32Array), cells = new List(Float32Array), owner = new List(Uint32Array)
  const hills = new Float32Array(HILLS * HILLS)
  const put = (w, x0, y0, x1, y1) => {
    const a = x0 / wide, b = y0 * wide, c = x1 / wide, d = y1 * wide
    cells.push(a); cells.push(b); cells.push(c); cells.push(d)
    owner.push(w)
    hill(hills, top.a[w], a, b, c, d)
  }
  par.push(-1); tok.push(-1); bot.push(-SLAB); top.push(0); area.push(1); deep.push(0)
  for (const v of [0, 0, wide, 1 / wide]) rect.push(v)

  // still to do, last in first out: text, lo, hi, branch lo, branch hi, mass, area, word below, plot
  const S = 12
  let todo = new Float64Array(S * 4096), n = 0
  const push = (...v) => {
    if (S * (n + 1) > todo.length) { const b = new Float64Array(2 * todo.length); b.set(todo); todo = b }
    todo.set(v, S * n++)
  }
  push(texts.root, 0, V, 0, BUCKETS, 1, 1, 0, 0, 0, wide, 1 / wide)
  while (n) {
    const o = S * --n
    let s = todo[o], lo = todo[o + 1], hi = todo[o + 2], j0 = todo[o + 3], j1 = todo[o + 4], m = todo[o + 5], P = todo[o + 6], w = todo[o + 7]
    let x0 = todo[o + 8], y0 = todo[o + 9], x1 = todo[o + 10], y1 = todo[o + 11]
    let x = texts.next[s]
    if (hi - lo === 1) {                   // a word is complete: put up its block
      const p = Math.min(P / area.a[w], 1), q = w
      w = par.n
      par.push(q); tok.push(lo); bot.push(top.a[q]); area.push(P); deep.push(deep.a[q] + 1)
      top.push(top.a[q] + Math.sqrt(area.a[q] * p * (1 - p)))
      rect.push(x0); rect.push(y0); rect.push(x1); rect.push(y1)
      s = x.kids?.get(lo) ?? -1            // and go on with the text it makes
      x = s < 0 ? null : texts.next[s]
      if (!x) { put(w, x0, y0, x1, y1); continue }
      lo = 0; hi = V; j0 = 0; j1 = BUCKETS; m = 1
    }
    const mid = (lo + hi) >> 1
    let left, jm = j0
    if (j1 - j0 > 1) {                     // whole branches
      jm = (j0 + j1) >> 1
      left = x.sum[x.from[jm]] - x.sum[x.from[j0]] + x.rest[jm] - x.rest[j0]
    } else {                               // inside one: what was not listed is spread evenly
      const a = x.from[j0], b = x.from[j0 + 1], u = find(x.word, lo, a, b), v = find(x.word, mid, u, b)
      const others = cut[j0 + 1] - cut[j0] - (b - a)
      left = x.sum[v] - x.sum[u] + (others ? (x.rest[j0 + 1] - x.rest[j0]) / others * (mid - lo - (v - u)) : 0)
    }
    left = Math.min(Math.max(left, 0), m)
    const p = left / m, across = x1 - x0 >= y1 - y0        // cut the longer side
    const cx = across ? x0 + p * (x1 - x0) : x1, cy = across ? y1 : y0 + p * (y1 - y0)
    const branch = j1 - j0 > 1
    if (m - left > 0) {
      const a = across ? cx : x0, b = across ? y0 : cy, A = P * (1 - p)
      if (A >= CELL) push(s, mid, hi, branch ? jm : j0, j1, m - left, A, w, a, b, x1, y1)
      else put(w, a, b, x1, y1)
    }
    if (left > 0) {
      const A = P * p
      if (A >= CELL) push(s, lo, mid, j0, branch ? jm : j1, left, A, w, x0, y0, cx, cy)
      else put(w, x0, y0, cx, cy)
    }
  }
  return { wide, par: par.done(), tok: tok.done(), bot: bot.done(), top: top.done(), area: area.done(), deep: deep.done(), rect: rect.done(), cells: cells.done(), owner: owner.done(), hills }
}

/** a random next word, as likely as the model thinks it is: a block on the ground, by its area. never: a word to leave out */
export function sample(c, never, random = Math.random) {
  let all = 0, pick = -1
  for (let w = 1; w < c.par.length; w++) {
    if (c.par[w] !== 0 || c.tok[w] === never) continue
    all += c.area[w]
    if (random() * all < c.area[w]) pick = w
  }
  return pick
}

/** a city from the start of a session in few bytes: its plots to 1 / 65535 of the ground */
export function freeze(c) {
  const n = c.par.length, m = c.owner.length, fine = v => Uint16Array.from(v, x => Math.round(Math.min(Math.max(x, 0), 1) * 65535))
  const parts = [new Uint32Array([n, m]), c.par, Float32Array.from(c.top), Float32Array.from(c.area), c.rect, c.owner, fine(c.cells), Uint16Array.from(c.tok)]
  return new Blob(parts)
}

export function thaw(b) {
  const [n, m] = new Uint32Array(b, 0, 2)
  let at = 8
  const take = (Type, k) => { const a = new Type(b, at, k); at += a.byteLength; return a }
  const par = take(Int32Array, n), top = Float64Array.from(take(Float32Array, n)), area = Float64Array.from(take(Float32Array, n)), rect = take(Float32Array, 4 * n)
  const owner = take(Uint32Array, m), cells = Float32Array.from(take(Uint16Array, 4 * m), v => v / 65535), tok = Int32Array.from(take(Uint16Array, n))
  const bot = new Float64Array(n), deep = new Uint16Array(n), hills = new Float32Array(HILLS * HILLS)
  bot[0] = -SLAB
  tok[0] = -1
  for (let w = 1; w < n; w++) { bot[w] = top[par[w]]; deep[w] = deep[par[w]] + 1 }
  for (let i = 0; i < m; i++) hill(hills, top[owner[i]], ...cells.subarray(4 * i, 4 * i + 4))
  return { wide: 1, par, tok, bot, top, area, deep, rect, cells, owner, hills }
}

function hill(hills, h, a, b, c, d) {
  for (let j = Math.ceil(b * HILLS); j < d * HILLS && j < HILLS; j++)
    for (let i = Math.ceil(a * HILLS); i < c * HILLS && i < HILLS; i++) hills[j * HILLS + i] = h
}

/** the first place from a to b with a word of at least w */
function find(words, w, a, b) {
  while (a < b) {
    const m = (a + b) >> 1
    if (words[m] < w) a = m + 1
    else b = m
  }
  return a
}

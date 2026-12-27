// A GPT on the GPU, made for one job: the next-word distributions of very many
// texts that share their beginnings.
//
// Every text is one more word on top of another text. So each one only stores
// the key and value of its own last word, in its own slot, and attention looks
// them up through the list of slots that lead to it. Nothing is ever copied,
// and texts of any length can be read side by side.

import { convert } from './convert.js'

export const BUCKETS = 256                 // the words are cut into this many branches of the tree
const BATCH = 128                          // texts read at once
const FINE = 2 ** 19                       // words with less of the ground than 1 / FINE only count towards their branch
const MOST = 1 << 19                       // so at most this many are listed per batch
const F = GPUBufferUsage

const pair = 'fn half4(v: vec2u) -> vec4f { return vec4f(unpack2x16float(v.x), unpack2x16float(v.y)); }\n'

const SHADERS = {
  // y = x W^T + b, four texts and four outputs at a time
  matmul: pair + `
override K: u32; override M: u32; override BIAS: bool;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> W: array<vec2u>;
@group(0) @binding(3) var<storage, read> bias: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let m = g.x; let b = g.y * 4;
  if (m >= M || b >= P.x) { return; }
  var y0 = vec4f(); var y1 = vec4f(); var y2 = vec4f(); var y3 = vec4f();
  let w = m * 4 * K; let x = b * K;
  for (var k = 0u; k < K; k++) {
    let w4 = mat4x4f(half4(W[w + k]), half4(W[w + K + k]), half4(W[w + 2 * K + k]), half4(W[w + 3 * K + k]));
    y0 += X[x + k] * w4;
    y1 += X[x + K + k] * w4;
    y2 += X[x + 2 * K + k] * w4;
    y3 += X[x + 3 * K + k] * w4;
  }
  var c = vec4f();
  if (BIAS) { c = half4(bias[m]); }
  let o = b * M + m;
  Y[o] = y0 + c; Y[o + M] = y1 + c; Y[o + 2 * M] = y2 + c; Y[o + 3 * M] = y3 + c;
}`,

  embed: pair + `
override D: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> rows: array<vec4u>;       // word, slot, length, threshold
@group(0) @binding(2) var<storage, read> wte: array<vec2u>;
@group(0) @binding(3) var<storage, read> wpe: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= P.x || g.x >= D) { return; }
  let r = rows[g.y];
  Y[g.y * D + g.x] = half4(wte[r.x * D + g.x]) + half4(wpe[(r.z - 1) * D + g.x]);
}`,

  norm: pair + `
override D: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read> W: array<vec2u>;
@group(0) @binding(3) var<storage, read> bias: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.x) { return; }
  let o = g.x * D; let one = vec4f(1);
  var mean = 0.; var v = 0.;
  for (var i = 0u; i < D; i++) { mean += dot(X[o + i], one); }
  mean /= f32(4 * D);
  for (var i = 0u; i < D; i++) { let e = X[o + i] - mean; v += dot(e, e); }
  let s = 1 / sqrt(v / f32(4 * D) + 1e-5);
  for (var i = 0u; i < D; i++) { Y[o + i] = (X[o + i] - mean) * s * half4(W[i]) + half4(bias[i]); }
}`,

  // put the keys and values of these words into their slots
  store: `
override D: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> Q: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> kv: array<vec2u>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= P.x || g.x >= 2 * D) { return; }
  let v = Q[(g.y * 3 + 1) * D + g.x];
  kv[rows[g.y].y * 2 * D + g.x] = vec2u(pack2x16float(v.xy), pack2x16float(v.zw));
}`,

  // one workgroup is one head of one text
  attend: pair + `
override D: u32; override H: u32; override HD: u32; override REACH: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> Q: array<vec4f>;
@group(0) @binding(3) var<storage, read> kv: array<vec2u>;
@group(0) @binding(4) var<storage, read> past: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<vec4f>;
var<workgroup> score: array<f32, 2048>;
@compute @workgroup_size(32) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  let b = g.y; let c = g.x * HD;
  let T = rows[b].z;
  let first = select(0u, T - REACH, REACH > 0 && T > REACH);
  let q = b * 3 * D + c;
  let s = 1 / sqrt(f32(4 * HD));
  for (var t = first + l; t < T; t += 32) {
    let k = past[b * P.y + t] * 2 * D + c;
    var a = 0.;
    for (var i = 0u; i < HD; i++) { a += dot(Q[q + i], half4(kv[k + i])); }
    score[t] = a * s;
  }
  workgroupBarrier();
  if (l == 0) {
    var m = -1e30; var z = 0.;
    for (var t = first; t < T; t++) { m = max(m, score[t]); }
    for (var t = first; t < T; t++) { let e = exp(score[t] - m); score[t] = e; z += e; }
    for (var t = first; t < T; t++) { score[t] /= z; }
  }
  workgroupBarrier();
  for (var i = l; i < HD; i += 32) {
    var v = vec4f();
    for (var t = first; t < T; t++) { v += score[t] * half4(kv[(past[b * P.y + t] * 2 + 1) * D + c + i]); }
    Y[b * D + c + i] = v;
  }
}`,

  add: `
override D: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> X: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y < P.x && g.x < D) { Y[g.y * D + g.x] += X[g.y * D + g.x]; }
}`,

  gelu: `
override D: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read_write> Y: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= P.x || g.x >= D) { return; }
  let x = Y[g.y * D + g.x];
  let t = clamp(.7978845608 * (x + .044715 * x * x * x), vec4f(-20), vec4f(20));     // tanh of large numbers is nan on some GPUs
  Y[g.y * D + g.x] = .5 * x * (1 + tanh(t));
}`,

  // softmax, one branch of the vocabulary at a time: the largest logit, and the sum relative to it
  peak: `
override V: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read> cut: array<u32>;
@group(0) @binding(3) var<storage, read_write> S: array<vec2f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= P.x) { return; }
  let o = g.y * V;
  var m = -1e30; var s = 0.;
  for (var i = cut[g.x]; i < cut[g.x + 1]; i++) { m = max(m, L[o + i]); }
  for (var i = cut[g.x]; i < cut[g.x + 1]; i++) { s += exp(L[o + i] - m); }
  S[g.y * ${BUCKETS} + g.x] = vec2f(m, s);
}`,

  total: `
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> S: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> Z: array<f32>;
@compute @workgroup_size(16) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.x) { return; }
  let o = g.x * ${BUCKETS};
  var m = -1e30; var s = 0.;
  for (var i = 0u; i < ${BUCKETS}; i++) { m = max(m, S[o + i].x); }
  for (var i = 0u; i < ${BUCKETS}; i++) { s += S[o + i].y * exp(S[o + i].x - m); }
  Z[g.x] = m + log(s);
}`,

  // list the words that are large enough to see, and add up the rest of each branch
  list: `
override V: u32;
@group(0) @binding(0) var<uniform> P: vec4u;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read> cut: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read> rows: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> count: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> branch: array<vec4u>;       // where its list starts, how long it is, the rest
@group(0) @binding(7) var<storage, read_write> words: array<vec2u>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.y >= P.x) { return; }
  let o = g.y * V; let z = Z[g.y]; let least = bitcast<f32>(rows[g.y].w);
  let edge = log(least) + z;
  var n = 0u; var rest = 0.;
  for (var i = cut[g.x]; i < cut[g.x + 1]; i++) {
    let l = L[o + i];
    if (l >= edge) { n++; } else { rest += exp(l - z); }
  }
  var at = 0u;
  if (n > 0) { at = atomicAdd(&count, n); }
  branch[g.y * ${BUCKETS} + g.x] = vec4u(at, n, bitcast<u32>(rest), 0);
  if (n == 0 || at + n > ${MOST}) { return; }
  for (var i = cut[g.x]; i < cut[g.x + 1]; i++) {
    let l = L[o + i];
    if (l >= edge) { words[at] = vec2u(i, bitcast<u32>(exp(l - z))); at++; }
  }
}`,
}

/** the branches of the tree at depth 8: a branch lo..hi always splits at (lo + hi) >> 1 */
export function branches(V) {
  let cut = [0, V]
  while (cut.length <= BUCKETS) cut = cut.flatMap((a, i) => i + 1 < cut.length ? [a, (a + cut[i + 1]) >> 1] : [a])
  return new Uint32Array(cut)
}

export class Model {
  /** fetch a packed model and stream it onto the GPU */
  static async load(base, name, progress = () => {}) {
    const r = await fetch(`${base}${name}.json`)
    if (!r.ok) throw new Error(`models/${name}.json is missing. Run: python web/export.py ${name}`)
    const info = await r.json(), m = new Model()
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('This browser offers no GPU to web pages.')
    m.device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } })
    m.lost = m.device.lost.then(e => { if (e.reason !== 'destroyed') throw new Error('The GPU stopped: ' + e.message) })
    m.lost.catch(() => {})
    m.info = info
    m.weights = {}
    const parts = Object.entries(info.tensors).map(([key, [at, size]]) => ({ key, at, size }))
    const keep = {}
    for (const p of parts) {
      if (p.key === 'order' || p.key === 'color') keep[p.key] = new Uint8Array(p.size)
      else m.weights[p.key] = m.device.createBuffer({ label: p.key, size: p.size, usage: F.STORAGE | F.COPY_DST })
    }
    const STEP = 1 << 22, chunk = new Uint8Array(STEP)
    let i = 0, inPart = 0, fill = 0, done = 0
    const flush = () => {
      if (!fill) return
      const p = parts[i]
      if (keep[p.key]) keep[p.key].set(chunk.subarray(0, fill), inPart)
      else m.device.queue.writeBuffer(m.weights[p.key], inPart, chunk, 0, fill)
      inPart += fill
      fill = 0
      if (inPart === p.size) { i++; inPart = 0 }
    }
    for await (const value of packed(base, info, progress)) {
      for (let o = 0; o < value.length;) {
        const n = Math.min(value.length - o, STEP - fill, parts[i].size - inPart - fill)
        chunk.set(value.subarray(o, o + n), fill)
        fill += n
        o += n
        if (fill === STEP || inPart + fill === parts[i].size) flush()
      }
      done += value.length
      if (!info.source) progress(done / info.bytes)
    }
    if (done !== info.bytes) throw new Error(`The download of ${info.label} is incomplete. Reload the page to try again.`)
    m.order = new Uint16Array(keep.order.buffer, 0, info.vocab)
    m.color = new Float32Array(keep.color.buffer)
    await m.build()
    return m
  }

  buffer(size, usage = F.STORAGE | F.COPY_DST | F.COPY_SRC) {
    return this.device.createBuffer({ size, usage })
  }

  async build() {
    const { info, device } = this, { dim, heads, vocab } = info, D = dim / 4, V = Math.ceil(vocab / 4)
    const make = async (kind, constants = {}) => device.createComputePipelineAsync({
      label: kind, layout: 'auto', compute: { module: device.createShaderModule({ label: kind, code: SHADERS[kind] }), constants },
    })
    const all = {
      embed: make('embed', { D }), norm: make('norm', { D }), store: make('store', { D }), add: make('add', { D }), gelu: make('gelu', { D: 4 * D }),
      qkv: make('matmul', { K: D, M: 3 * D, BIAS: 1 }), square: make('matmul', { K: D, M: D, BIAS: 1 }), up: make('matmul', { K: D, M: 4 * D, BIAS: 1 }),
      down: make('matmul', { K: 4 * D, M: D, BIAS: 1 }), head: make('matmul', { K: D, M: V, BIAS: 0 }),
      peak: make('peak', { V: 4 * V }), total: make('total'), list: make('list', { V: 4 * V }),
    }
    for (const reach of new Set(info.reach)) all['attend' + reach] = make('attend', { D, H: heads, HD: D / heads, REACH: reach })
    this.pipe = Object.fromEntries(await Promise.all(Object.entries(all).map(async ([k, v]) => [k, await v])))
    const cut = branches(vocab)
    this.b = {
      P: this.buffer(16, F.UNIFORM | F.COPY_DST), rows: this.buffer(BATCH * 16), past: this.buffer(BATCH * info.block * 4), cut: this.buffer(cut.byteLength),
      x: this.buffer(BATCH * dim * 4), n: this.buffer(BATCH * dim * 4), q: this.buffer(BATCH * dim * 12), a: this.buffer(BATCH * dim * 4), y: this.buffer(BATCH * dim * 4),
      f: this.buffer(BATCH * dim * 16), L: this.buffer(BATCH * V * 16), S: this.buffer(BATCH * BUCKETS * 8), Z: this.buffer(BATCH * 4),
      count: this.buffer(4), branch: this.buffer(BATCH * BUCKETS * 16), words: this.buffer(MOST * 8),
    }
    device.queue.writeBuffer(this.b.cut, 0, cut)
    this.most = Math.min(32768, Math.floor(device.limits.maxStorageBufferBindingSize / (dim * 4)))       // slots
    this.slots = 0
    this.reserve(2048)
    this.spare = []
  }

  /** room for the keys and values of n texts */
  reserve(n) {
    if (n <= this.slots) return
    n = Math.min(Math.max(n, 2 * this.slots), this.most)
    const { info, device, b, pipe, weights: w } = this, old = this.kv, size = info.dim * 4
    this.kv = info.reach.map(() => this.buffer(n * size))
    if (old) {
      const e = device.createCommandEncoder()
      old.forEach((k, i) => e.copyBufferToBuffer(k, 0, this.kv[i], 0, this.slots * size))
      device.queue.submit([e.finish()])
      old.forEach(k => k.destroy())
    }
    this.slots = n
    const D = info.dim / 4, V = Math.ceil(info.vocab / 4), steps = this.steps = []
    const step = (name, x, y, ...buffers) => steps.push({ pipe: pipe[name], x, y, group: device.createBindGroup({
      layout: pipe[name].getBindGroupLayout(0), entries: [b.P, ...buffers].map((buffer, binding) => ({ binding, resource: { buffer } })) }) })
    const wide = m => Math.ceil(m / 8), flat = m => Math.ceil(m / 64)
    const rows = -1, few = -8, sixteen = -16       // how the number of workgroups follows from the number of texts
    step('embed', flat(D), rows, b.rows, w.wte, w.wpe, b.x)
    for (let i = 0; i < info.layers; i++) {
      const h = k => [w[`h.${i}.${k}.weight`], w[`h.${i}.${k}.bias`]]
      step('norm', sixteen, 1, b.x, ...h('ln_1'), b.n)
      step('qkv', wide(3 * D), few * 4, b.n, ...h('attn.c_attn'), b.q)
      step('store', flat(2 * D), rows, b.rows, b.q, this.kv[i])
      step('attend' + info.reach[i], info.heads, rows, b.rows, b.q, this.kv[i], b.past, b.a)
      step('square', wide(D), few * 4, b.a, ...h('attn.c_proj'), b.y)
      step('add', flat(D), rows, b.y, b.x)
      step('norm', sixteen, 1, b.x, ...h('ln_2'), b.n)
      step('up', wide(4 * D), few * 4, b.n, ...h('mlp.c_fc'), b.f)
      step('gelu', flat(4 * D), rows, b.f)
      step('down', wide(D), few * 4, b.f, ...h('mlp.c_proj'), b.y)
      step('add', flat(D), rows, b.y, b.x)
    }
    this.body = steps.length
    step('norm', sixteen, 1, b.x, w['ln_f.weight'], w['ln_f.bias'], b.n)
    step('head', wide(V), few * 4, b.n, w.wte, w['ln_f.bias'], b.L)          // its bias is not used
    step('peak', BUCKETS / 8, few, b.L, b.cut, b.S)
    step('total', sixteen, 1, b.S, b.Z)
    step('list', BUCKETS / 8, few, b.L, b.cut, b.Z, b.rows, b.count, b.branch, b.words)
  }

  /**
   * Read some texts, at most BATCH: rows of { word, slot, share, past }, past being
   * the slots of all its words, share its part of the ground. Without a share only
   * the keys and values are stored. Returns a promise of each one's distribution.
   */
  read(rows) {
    const { device, b } = this, B = rows.length, T = Math.max(...rows.map(r => r.past.length)), ask = rows.some(r => r.share)
    const R = new Uint32Array(B * 4), f = new Float32Array(R.buffer), past = new Uint32Array(B * T)
    let sum = 0
    rows.forEach((r, i) => {
      R.set([r.word, r.slot, r.past.length], i * 4)
      f[i * 4 + 3] = 1 / (FINE * (r.share || 1))
      past.set(r.past, i * T)
      sum += r.share ? Math.min(this.info.vocab, r.share * FINE) : 0
    })
    device.queue.writeBuffer(b.P, 0, new Uint32Array([B, T, 0, 0]))
    device.queue.writeBuffer(b.rows, 0, R)
    device.queue.writeBuffer(b.past, 0, past)
    device.queue.writeBuffer(b.count, 0, new Uint32Array(1))
    const e = device.createCommandEncoder(), pass = e.beginComputePass()
    const size = n => n > 0 ? n : Math.ceil(B / -n)
    for (const s of ask ? this.steps : this.steps.slice(0, this.body)) {
      pass.setPipeline(s.pipe)
      pass.setBindGroup(0, s.group)
      pass.dispatchWorkgroups(size(s.x), size(s.y))
    }
    pass.end()
    if (!ask) {
      device.queue.submit([e.finish()])
      return Promise.resolve([])
    }
    const table = B * BUCKETS * 16, listed = Math.min(Math.ceil(sum) + 1024, MOST), bytes = 16 + table + listed * 8
    let at = this.spare.findIndex(s => s.size >= bytes)
    const out = at >= 0 ? this.spare.splice(at, 1)[0] : this.buffer(Math.max(bytes, 1 << 20), F.MAP_READ | F.COPY_DST)
    e.copyBufferToBuffer(b.count, 0, out, 0, 4)
    e.copyBufferToBuffer(b.branch, 0, out, 16, table)
    e.copyBufferToBuffer(b.words, 0, out, 16 + table, listed * 8)
    device.queue.submit([e.finish()])
    return Promise.race([out.mapAsync(GPUMapMode.READ, 0, bytes), this.lost]).then(() => {
      const all = out.getMappedRange(0, bytes), n = new Uint32Array(all, 0, 1)[0]
      if (n > listed) throw new Error(`more words than expected (${n} > ${listed})`)
      const u = new Uint32Array(all, 16, B * BUCKETS * 4), v = new Float32Array(all, 16, B * BUCKETS * 4)
      const id = new Uint32Array(all, 16 + table, listed * 2), p = new Float32Array(all, 16 + table, listed * 2)
      const nodes = rows.map((_, i) => new Next(u, v, id, p, i * BUCKETS * 4))
      out.unmap()
      this.spare.push(out)
      return nodes
    })
  }

  destroy() { this.device.destroy() }
}

/** what comes next after one text: the words in the order of the tree, and what is left in each branch */
export class Next {
  constructor(u, v, id, p, o) {
    const from = this.from = new Uint32Array(BUCKETS + 1), rest = this.rest = new Float64Array(BUCKETS + 1)
    for (let j = 0; j < BUCKETS; j++) {
      from[j + 1] = from[j] + u[o + 4 * j + 1]
      rest[j + 1] = rest[j] + v[o + 4 * j + 2]
    }
    const n = from[BUCKETS]
    this.word = new Uint16Array(n)
    this.p = new Float32Array(n)
    this.sum = new Float64Array(n + 1)
    for (let j = 0, k = 0; j < BUCKETS; j++) {
      for (let a = 2 * u[o + 4 * j], end = a + 2 * u[o + 4 * j + 1]; a < end; a += 2, k++) {
        this.word[k] = id[a]
        this.p[k] = p[a + 1]
        this.sum[k + 1] = this.sum[k] + p[a + 1]
      }
    }
    this.kids = null                       // word -> slot, for the texts that go on
  }
}

/** the bytes of a packed model, piece by piece. The browser keeps them, so that they are only downloaded once */
async function* packed(base, info, progress) {
  const store = await globalThis.caches?.open('llm-cities').catch(() => null), address = f => new URL(`${base}${f}?${info.sha256.slice(0, 16)}`, location.href).href
  const files = info.source ? [`${info.name}.packed`] : info.files, get = async f => {
    const r = await fetch(address(f))
    if (!r.ok) throw new Error(`Could not load ${f} (${r.status}). Reload the page to try again.`)
    return r
  }
  for (const f of files) {
    let r = await store?.match(address(f))
    if (!r) {
      r = info.source ? new Response(await convert(info, new Uint8Array(await (await get(info.files[0])).arrayBuffer()), progress)) : await get(f)
      store?.put(address(f), r.clone()).catch(() => {})       // no room: download it again next time
    }
    const reader = r.body.getReader()
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      yield value
    }
  }
  // forget older versions of this model
  const mine = new URL(`${base}${info.name}`, location.href).href, now = files.map(address)
  for (const q of await store?.keys() ?? []) if (/^[.?]/.test(q.url.slice(mine.length)) && q.url.startsWith(mine) && !now.includes(q.url)) store.delete(q)
}

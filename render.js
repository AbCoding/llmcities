// Draws a city on the GPU: quickly while the view moves, and better with every
// sample once it stands still.

import * as S from './shaders.js'
import { GRID, LEVELS, SLAB } from './shaders.js'

const FOV = 28 * Math.PI / 180
const SPAN = 2 * Math.tan(FOV / 2)
const SETTLED = 128                        // samples of a finished picture
const SHOW = new Set([4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128])
const PIXELS = 2.4e6                       // draw at most this many, fewer if this GPU is slow
const F = GPUBufferUsage
const add = (a, b, k = 1) => a.map((v, i) => v + k * b[i])

/** an eye that looks at a point from some way away */
export class View {
  constructor(at, yaw, pitch, away) { Object.assign(this, { at, yaw, pitch, away }) }

  copy() { return new View(this.at.slice(), this.yaw, this.pitch, this.away) }

  axes() {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch)
    return [[-sy * cp, -sp, -cy * cp], [cy, 0, -sy], [-sy * sp, cp, -cy * sp]]
  }

  /** the ray through a point of the picture, x and y from 0 to 1 */
  ray(x, y, aspect) {
    const [f, r, u] = this.axes(), w = SPAN * Math.max(aspect, 1), h = SPAN * Math.max(1 / aspect, 1)
    return [add(this.at, f, -this.away), add(add(f, r, (x - .5) * w), u, (.5 - y) * h)]
  }

  /** the same view with everything moved in the picture, x to the right and y up, by a part of its size, from farther away */
  beside(x, y, far, aspect) {
    const [, r, u] = this.axes(), away = this.away * far
    return new View(add(add(this.at, r, -x * SPAN * Math.max(aspect, 1) * away), u, -y * SPAN * Math.max(1 / aspect, 1) * away), this.yaw, this.pitch, away)
  }

  /** where a point is in the picture, from 0 to 1 */
  project(p, aspect) {
    const [f, r, u] = this.axes(), d = add(add(p, this.at, -1), f, this.away), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], z = dot(d, f)
    return z > 0 ? [.5 + dot(d, r) / z / (SPAN * Math.max(aspect, 1)), .5 - dot(d, u) / z / (SPAN * Math.max(1 / aspect, 1))] : null
  }

  /** stand on the axis of the city, just far enough away to see all of it from every side */
  static of(city, yaw = .62, pitch = .5) {
    const n = Math.sqrt(city.hills.length), wide = city.wide, points = []
    let high = 0
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const h = city.hills[j * n + i]
      high = Math.max(high, h)
      points.push([i / (n - 1) * wide, h, j / (n - 1) / wide])
    }
    for (const x of [0, wide]) for (const z of [0, 1 / wide]) points.push([x, -SLAB, z])
    const v = new View([wide / 2, high / 2, .5 / wide], yaw, pitch, 6 + high), half = SPAN / 2
    for (let k = 0; k < 12; k++) {
      let lo = 0, hi = 0, side = 0
      for (let a = 0; a < 8; a++) {
        const [f, r, u] = new View(v.at, a * Math.PI / 4 + .3, pitch, v.away).axes(), eye = add(v.at, f, -v.away)
        for (const p of points) {
          const x = p[0] - eye[0], y = p[1] - eye[1], z = p[2] - eye[2], d = (x * f[0] + y * f[1] + z * f[2]) * half
          const b = (x * u[0] + y * u[1] + z * u[2]) / d
          lo = Math.min(lo, b); hi = Math.max(hi, b)
          side = Math.max(side, Math.abs(x * r[0] + z * r[2]) / d)
        }
      }
      v.at[1] += (hi + lo) / 2 * half * v.away / Math.cos(pitch)
      v.away *= Math.max(side, (hi - lo) / 2) / .9
    }
    v.away *= 1.24                         // leave some floor for the caption
    v.at[1] -= .075 * SPAN * v.away / Math.cos(pitch)
    return v
  }
}

export class Renderer {
  static async start(canvas) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return null
    const r = new Renderer(), device = r.device = await adapter.requestDevice()
    r.canvas = canvas
    r.context = canvas.getContext('webgpu')
    r.format = navigator.gpu.getPreferredCanvasFormat()
    r.context.configure({ device, format: r.format, alphaMode: 'opaque' })
    r.pixels = PIXELS
    r.times = []
    r.flying = 0
    r.n = 0
    const module = (label, code) => device.createShaderModule({ label, code })
    const compute = (label, code, entryPoint = 'main', constants = {}) =>
      device.createComputePipelineAsync({ label, layout: 'auto', compute: { module: module(label, code), entryPoint, constants } })
    const kinds = ['height', 'pyramid', 'quick', 'expose', 'pick', 'smooth', 'join']
    const made = await Promise.all([S.HEIGHT, S.PYRAMID, S.QUICK, S.EXPOSE, S.PICK, S.SMOOTH, S.JOIN].map((c, i) => compute(kinds[i], c)))
    r.pipe = Object.fromEntries(kinds.map((k, i) => [k, made[i]]))
    const plots = module('plots', S.PLOTS)
    r.pipe.plots = await device.createRenderPipelineAsync({
      label: 'plots', layout: 'auto', primitive: { topology: 'triangle-strip' },
      vertex: { module: plots, buffers: [
        { arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
        { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'uint32' }] }] },
      fragment: { module: plots, targets: [{ format: 'r32uint' }] },
    })
    r.compute = compute
    r.film = module('film', S.FILM)
    r.grid = device.createTexture({ size: [GRID, GRID], format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING })
    r.peaks = device.createTexture({ size: [GRID, GRID], mipLevelCount: LEVELS, format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING })
    const level = baseMipLevel => r.peaks.createView({ baseMipLevel, mipLevelCount: 1 })
    r.levels = Array.from({ length: LEVELS - 1 }, (_, i) => r.bind(r.pipe.pyramid, level(i), level(i + 1)))
    r.level0 = level(0)
    r.view = r.buffer(128, F.UNIFORM | F.COPY_DST)
    r.eyes = r.buffer(128, F.UNIFORM | F.COPY_DST)       // the view a pick is made in
    r.found = r.buffer(16, F.STORAGE | F.COPY_SRC)
    r.answer = r.buffer(16, F.MAP_READ | F.COPY_DST)
    r.pass = [0, 1, 2, 3, 4].map(() => r.buffer(32, F.UNIFORM | F.COPY_DST))
    return r
  }

  buffer(size, usage = F.STORAGE | F.COPY_DST) { return this.device.createBuffer({ size: Math.max(size, 16), usage }) }

  bind(pipe, ...things) {
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
      entries: things.map((t, binding) => ({ binding, resource: t instanceof GPUBuffer ? { buffer: t } : t })) })
  }

  /** a new city; color has three numbers for every word of the vocabulary. With lit, only those words keep theirs */
  set(city, color, lit = null) {
    const { device } = this, n = city.par.length
    for (const b of [this.words, this.now, this.cells, this.owner]) b?.destroy()
    const f = new Float32Array(12 * n), i = new Int32Array(f.buffer)
    for (let w = 0; w < n; w++) {
      f.set(city.rect.subarray(4 * w, 4 * w + 4), 12 * w)
      if (w) f.set(color.subarray(3 * city.tok[w], 3 * city.tok[w] + 3), 12 * w + 4)
      else f.set([.0685, .0595, .1384], 4)
      if (lit && w && !lit.has(w)) {
        const o = 12 * w + 4, l = .2126 * f[o] + .7152 * f[o + 1] + .0722 * f[o + 2]
        f.set([.022 + .10 * l, .021 + .095 * l, .034 + .13 * l], o)
      }
      f[12 * w + 7] = city.bot[w]
      i[12 * w + 8] = city.par[w]
    }
    const upload = (a, usage) => { const b = this.buffer(a.byteLength, usage | F.COPY_DST); device.queue.writeBuffer(b, 0, a); return b }
    this.words = upload(f, F.STORAGE)
    this.now = this.buffer(4 * n)
    this.cells = upload(city.cells, F.VERTEX)
    this.owner = upload(city.owner, F.VERTEX)
    const e = device.createCommandEncoder()
    const p = e.beginRenderPass({ colorAttachments: [{ view: this.grid.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] })
    p.setPipeline(this.pipe.plots)
    p.setVertexBuffer(0, this.cells)
    p.setVertexBuffer(1, this.owner)
    p.draw(4, city.owner.length)
    p.end()
    device.queue.submit([e.finish()])
    this.city = city
    this.heights = this.bind(this.pipe.height, this.grid.createView(), this.now, this.level0)
    this.scene = null
    this.build(city.top)
  }

  /** the city with the top of every word at these heights */
  build(top) {
    const { device } = this
    device.queue.writeBuffer(this.now, 0, Float32Array.from(top))
    this.roof = top.reduce((a, b) => Math.max(a, b), 0) + 1e-5
    const e = device.createCommandEncoder(), p = e.beginComputePass()
    p.setPipeline(this.pipe.height)
    p.setBindGroup(0, this.heights)
    p.dispatchWorkgroups(GRID / 16, GRID / 16)
    p.setPipeline(this.pipe.pyramid)
    this.levels.forEach((g, i) => {
      p.setBindGroup(0, g)
      const k = Math.ceil((GRID >> i + 1) / 8)
      p.dispatchWorkgroups(k, k)
    })
    p.end()
    device.queue.submit([e.finish()])
  }

  /** match the size of the page */
  resize() {
    const { canvas } = this, k = Math.min(devicePixelRatio, Math.sqrt(this.pixels / Math.max(canvas.clientWidth * canvas.clientHeight, 1)))
    const W = Math.max(Math.round(canvas.clientWidth * k), 64), H = Math.max(Math.round(canvas.clientHeight * k), 64)
    if (W === this.W && H === this.H) return false
    Object.assign(this, { W, H })
    canvas.width = W; canvas.height = H
    for (const b of Object.values(this.image ?? {})) b.destroy()
    this.image = {}
    for (const k of ['lit', 'extra', 'albedo', 'guide', 'full', 'lit1', 'extra1', 'lit2', 'extra2', 'quick', 'done']) this.image[k] = this.buffer(W * H * 16)
    this.K = Math.max(Math.floor(Math.min(W, H) / 200), 1)
    const small = Math.floor(W / this.K) * Math.floor(H / this.K) * 16
    for (const k of ['near', 'wide', 'glow']) this.image[k] = this.buffer(small)
    this.scene = this.after = null
    return true
  }

  /** the pipelines and groups that depend on the size */
  async prepare() {
    const { K, device } = this
    this.sized ??= {}
    this.sized[K] ??= Promise.all([this.compute('glow', S.GLOW, 'first', { K }), this.compute('glow2', S.GLOW2, 'main', { K }),
      device.createRenderPipelineAsync({ label: 'film', layout: 'auto', vertex: { module: this.film }, fragment: { module: this.film, constants: { K }, targets: [{ format: this.format }] } })])
    const [glow, glow2, film] = await this.sized[K], i = this.image
    if (K !== this.K || this.after) return
    const p = this.pass, smooth = (u, a, b, c, d) => this.bind(this.pipe.smooth, u, i.guide, a, b, c, d)
    this.after = {
      glow: [glow, this.bind(glow, p[4], i.quick, i.done, i.near, i.wide)], glow2: [glow2, this.bind(glow2, p[4], i.near, i.wide, i.glow)],
      film: [film, this.bind(film, p[4], i.quick, i.done, i.glow)],
      smooth: [smooth(p[0], i.lit, i.extra, i.lit1, i.extra1), smooth(p[1], i.lit1, i.extra1, i.lit2, i.extra2), smooth(p[2], i.lit2, i.extra2, i.lit1, i.extra1)],
      join: this.bind(this.pipe.join, p[3], i.lit1, i.extra1, i.albedo, i.full, i.lit, i.extra, i.done),
    }
  }

  looks(view, x = 0, y = 0) {
    const { W, H, city } = this, aspect = W / H, [f, r, u] = view.axes()
    const w = SPAN * Math.max(aspect, 1), h = SPAN * Math.max(1 / aspect, 1)
    const light = [0, 1, 2].map(i => -.74 * r[i] + (i === 1 ? .66 : 0) + .30 * [-r[2], 0, r[0]][i]), l = Math.hypot(...light)      // from the left, a little behind you
    const out = new Float32Array(32)
    out.set([...add(view.at, f, -view.away), city.wide, ...f, this.roof, ...r.map(v => v * w), h / H, ...u.map(v => v * h), 0,
      ...light.map(v => v / l), view.away, W, H, 0, Math.max(city.wide, 1 / city.wide) * (1 + .35 * this.roof), x, y])
    new Uint32Array(out.buffer)[22] = this.n
    return out
  }

  /** draw one frame. shared: a model is using the GPU too, so how long it takes says nothing. Returns whether there is more to come */
  frame(view, moved, shared) {
    if (!this.city || !this.after || this.flying > 1) return true
    if (!moved && this.n >= SETTLED) return false
    const { device, W, H, pipe, image: i, after, pass } = this
    if (moved) this.n = 0
    if (!this.scene) {
      const all = [this.view, this.grid.createView(), this.peaks.createView(), this.words, this.now]
      this.scene = { quick: this.bind(pipe.quick, ...all, i.quick), expose: this.bind(pipe.expose, ...all, i.lit, i.extra, i.albedo, i.guide, i.full),
        pick: this.bind(pipe.pick, this.eyes, ...all.slice(1), this.found) }
    }
    device.queue.writeBuffer(this.view, 0, this.looks(view))
    const e = device.createCommandEncoder(), x = Math.ceil(W / 8), y = Math.ceil(H / 8)
    const p = e.beginComputePass(), run = (pipeline, group, a = x, b = y) => { p.setPipeline(pipeline); p.setBindGroup(0, group); p.dispatchWorkgroups(a, b) }
    let show = moved
    if (moved) run(pipe.quick, this.scene.quick)
    else {
      run(pipe.expose, this.scene.expose)
      show = SHOW.has(++this.n)
    }
    if (show) {
      const n = Math.max(this.n, 1), blend = Math.min(this.n / 12, 1)
      pass.forEach((b, k) => {
        const u = new ArrayBuffer(32)
        new Uint32Array(u).set([W, H, 1 << k, k < 2 ? 1 : 0])
        new Float32Array(u).set([k ? 1 : 1 / n, 4 / Math.sqrt(n), blend, 1 / n], 4)
        device.queue.writeBuffer(b, 0, u)
      })
      if (this.n) {
        after.smooth.forEach(g => run(pipe.smooth, g))
        run(pipe.join, after.join)
      }
      const a = Math.ceil(W / this.K / 8), b = Math.ceil(H / this.K / 8)
      run(...after.glow, a, b)
      run(...after.glow2, a, b)
    }
    p.end()
    if (show) this.develop(e)
    device.queue.submit([e.finish()])
    this.flying++
    const start = performance.now(), alone = this.flying === 1
    device.queue.onSubmittedWorkDone().then(() => {
      this.flying--
      if (moved && alone && !shared) this.pace(performance.now() - start)
    })
    return true
  }

  develop(e) {
    const p = e.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] })
    p.setPipeline(this.after.film[0])
    p.setBindGroup(0, this.after.film[1])
    p.draw(3)
    p.end()
  }

  /** draw fewer pixels if even the simple picture takes too long, and more again when it does not */
  pace(ms) {
    this.times.push(ms)
    if (this.times.length < 12) return
    if (Math.min(...this.times) > 30 && this.pixels > 3e5) this.pixels *= .6
    else if (Math.max(...this.times) < 9 && this.pixels < PIXELS) this.pixels = Math.min(this.pixels / .6, PIXELS)
    this.times = []
  }

  /** the word at a point of the picture and how far away it is, or null while another answer is on its way */
  async pick(view, x, y) {
    if (!this.scene || this.asking) return null
    this.asking = true
    try {
      const { device, city } = this
      device.queue.writeBuffer(this.eyes, 0, this.looks(view, x, y))
      const e = device.createCommandEncoder(), p = e.beginComputePass()
      p.setPipeline(this.pipe.pick)
      p.setBindGroup(0, this.scene.pick)
      p.dispatchWorkgroups(1)
      p.end()
      e.copyBufferToBuffer(this.found, 0, this.answer, 0, 16)
      device.queue.submit([e.finish()])
      await this.answer.mapAsync(GPUMapMode.READ)
      const [word, far, face] = new Float32Array(this.answer.getMappedRange())
      this.answer.unmap()
      return { city, word, far: face < 0 ? view.away : far }
    } finally { this.asking = false }
  }

  /** the picture as it is now, with its caption, as a PNG */
  async photo(text, font) {
    const e = this.device.createCommandEncoder()
    this.develop(e)
    this.device.queue.submit([e.finish()])
    const { W, H } = this, c = new OffscreenCanvas(W, H), g = c.getContext('2d'), size = Math.min(W, H) / 19
    g.drawImage(this.canvas, 0, 0)
    g.font = `italic ${size}px ${font}`
    g.fillStyle = '#e2d8c8'
    g.textAlign = 'center'
    g.fillText(text, W / 2, H - size * .95, W * .92)
    return c.convertToBlob({ type: 'image/png' })
  }
}

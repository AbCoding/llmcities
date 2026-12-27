// The whole picture: every city you stepped through, one inside the other.
//
// Each city stands on one roof of the city before it, far smaller. The peak's
// own coordinates are used throughout, because seen from the start it can be
// too small for the numbers to tell its corners apart.

import { View } from './render.js'

export class Journey {
  /** stages: { city, word, context } from the start to the peak, word being the roof that the next one stands on */
  constructor(stages) {
    this.stages = stages
    let o = [0, 0, 0], s = 1
    for (let i = stages.length - 1; i >= 0; i--) {
      const { city: c, word: w } = stages[i]
      if (w >= 0) {
        const k = Math.sqrt(c.area[w]), at = [c.rect[4 * w], c.top[w], c.rect[4 * w + 1]]
        o = o.map((v, j) => at[j] + k * v)
        s *= k
      }
      stages[i].o = o                      // where the peak's ground is in this city, and how large
      stages[i].s = s
    }
  }

  get last() { return this.stages.length - 1 }

  /** a point of the peak's city, as a point of an earlier one */
  outward(p, i) { const { o, s } = this.stages[i]; return p.map((v, j) => o[j] + s * v) }

  /** the top of the peak */
  peak(i) {
    const c = this.stages[this.last].city
    return this.outward([c.wide / 2, c.high, .5 / c.wide], i)
  }

  /** all of the first city, seen from the side that the peak is on */
  start(yaw, pitch) {
    const c = this.stages[0].city, p = this.peak(0), x = p[0] - c.wide / 2, z = p[2] - .5 / c.wide
    if (Math.hypot(x, z) > .02) {
      const to = Math.atan2(x, z)
      yaw = to + 2 * Math.PI * Math.round((yaw - to) / (2 * Math.PI))
    }
    return View.of(c, yaw, pitch)
  }

  /** part u of the way from near, a view of the peak, to far, a view of the first city: { stage, view } */
  between(near, far, u) {
    const { o, s } = this.stages[0], a = near.away, b = far.away / s, end = far.at.map((v, j) => (v - o[j]) / s)
    const away = a * (b / a) ** u, k = Math.abs(b / a - 1) < 1e-6 ? u : (away - a) / (b - a)
    const at = near.at.map((v, j) => v + (end[j] - v) * k)
    let i = this.last                      // the innermost city that still fills the picture
    while (i > 0 && away * this.stages[i].s > (this.stages[i].city.far ??= View.of(this.stages[i].city).away) * 1.02) i--
    const mix = (x, y) => x + (y - x) * u
    return { stage: i, view: new View(this.outward(at, i), mix(near.yaw, far.yaw), mix(near.pitch, far.pitch), away * this.stages[i].s) }
  }

  /** the words of a city that lead to the peak, as far as it can show them. place: token -> its place in the tree */
  lit(i, place) {
    const c = this.stages[i].city, out = new Set()
    let on = 0
    for (const t of this.stages[this.last].context.slice(this.stages[i].context.length)) {
      let w = on + 1
      while (w < c.par.length && !(c.par[w] === on && c.tok[w] === place[t])) w++
      if (w === c.par.length) break
      out.add(on = w)
    }
    return out
  }
}

// The models and the building of cities, away from the page so that it stays smooth.

import { Model } from './model.js'
import { Texts, city } from './city.js'

const models = {}
let ticket = 0

self.onmessage = async ({ data: q }) => {
  const mine = q.ticket
  if (q.context) ticket = mine             // without one, it is only about getting ready
  try {
    models[q.model] ??= Model.load('models/', q.model, percent(part => self.postMessage({ type: 'loading', model: q.model, part })))
    const model = await models[q.model].catch(e => { delete models[q.model]; throw e })
    if (!q.context) return
    await queue(async () => {
      if (ticket !== mine) return
      const start = performance.now(), texts = new Texts(model, q.context)
      for (const bits of q.bits) {
        await texts.grow(2 ** -bits, () => ticket === mine)
        if (ticket !== mine) return
        const read = performance.now() - start, c = city(texts, q.wide)
        self.postMessage({ type: 'city', ticket: mine, city: c, texts: texts.count, ms: read, last: bits === q.bits.at(-1) },
          Object.values(c).filter(v => v.buffer).map(v => v.buffer))
      }
    })
  } catch (e) {
    console.error(e)
    self.postMessage({ type: 'error', ticket: mine, model: q.model, message: e.message })
  }
}

// one at a time: the texts of a model share its slots
let last = Promise.resolve()
const queue = f => last = last.catch(() => {}).then(f)

/** tell only when it makes a difference of one percent */
const percent = tell => { let old = -1; return part => { const p = Math.floor(100 * part); if (p > old) tell((old = p) / 100) } }

// The models and the building of cities, away from the page so that it stays smooth.

import { Model } from './model.js'
import { Texts, city } from './city.js'

const models = {}
let ticket = 0

self.onmessage = async ({ data: q }) => {
  const mine = q.ticket
  ticket = mine
  try {
    models[q.model] ??= Model.load('models/', q.model, part => self.postMessage({ type: 'loading', model: q.model, part }))
    const model = await models[q.model].catch(e => { delete models[q.model]; throw e })
    if (!q.context) return self.postMessage({ type: 'model', model: q.model, info: strip(model.info), order: model.order, color: model.color })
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

const strip = ({ tensors, source, ...info }) => info

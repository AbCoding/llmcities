// The homepage: which city stands beside each part of the text.

/** model and idea: a city that was built beforehand. height: how many words high. pitch: how steeply you look down. tag: what the labels of its widest blocks say */
export const SCENES = {
  ground: { model: 'tinystories', idea: 1, height: 0, pitch: .85 },
  plots: { model: 'tinystories', idea: 1, height: 1, pitch: .85, tag: 'share' },
  all: { model: 'tinystories', idea: 1 },
  tower: { model: 'gpt2', idea: 2 },
  bits: { model: 'tinystories', idea: 1, height: 1, pitch: .85, tag: 'bits' },
}

const SAY = { share: p => `${Math.round(100 * p)}%`, bits: p => `${(-Math.log2(p)).toFixed(1)} bits` }

/** label the four widest blocks on the ground. say: word -> its text. project: a point -> its place in the picture */
export function tags(box, tag, city, say, project, { clientWidth, clientHeight }) {
  box.hidden = !tag
  if (!tag) return
  if (box.city !== city || box.tag !== tag) {
    Object.assign(box, { city, tag })
    const first = []
    for (let w = 1; w < city.par.length; w++) if (city.par[w] === 0) first.push(w)
    box.replaceChildren(...first.sort((a, b) => city.area[b] - city.area[a]).slice(0, 4).map(w => {
      const e = document.createElement('span'), b = document.createElement('b')
      b.textContent = say(w).trim()
      e.append(b, ` ${SAY[tag](city.area[w])}`)
      e.word = w
      return e
    }))
  }
  const taken = []
  for (const e of box.children) {
    const [x0, z0, x1, z1] = city.rect.subarray(4 * e.word, 4 * e.word + 4), p = project([(x0 + x1) / 2, city.top[e.word], (z0 + z1) / 2])
    if (!p) continue
    const w = e.offsetWidth + 4, h = e.offsetHeight + 4, x = p[0] * clientWidth, free = y => taken.every(t => Math.abs(t.x - x) >= (t.w + w) / 2 || Math.abs(t.y - y) >= (t.h + h) / 2)
    const y = [0, 1, -1, 2, -2].map(k => p[1] * clientHeight + k * h).find(free) ?? p[1] * clientHeight
    taken.push({ x, y, w, h })
    e.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`
  }
}

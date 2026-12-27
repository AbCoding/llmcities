// The page. Stepping onto a word makes its roof the new ground: its city is
// worked out by the worker, and takes over in the same place on the screen.

import { Renderer, View } from './render.js'
import { Tokenizer, END } from './tokenizer.js'
import { Journey } from './journey.js'
import { fetchInfo, fetchWords, fetchCity } from './load.js'
import { thaw, sample } from './city.js'

const $ = s => document.querySelector(s)
const canvas = $('#city'), phrase = $('#phrase'), label = $('#label'), status = $('#status'), form = $('#caption')
const NAMES = { tinystories: 'TinyStories', gpt2: 'GPT-2' }
const BITS = [8, 10, 12]                   // follow texts down to probability 2^-bits, in steps
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches

const IDEAS = [...$('#ideas').querySelectorAll('button')].map(b => b.textContent)       // their cities are built beforehand
const known = {}                           // model -> its info, order, color, and the place of every token in the tree
const ready = {}                           // model -> whether it has its weights
let early = false                          // the city you see is one that was built beforehand
let name, text, ticket = 0
let context = []                           // token ids
let steps = []                             // where you came from: { city, context, word, view }
let city = null, view = null, goal = null, before = null
let pending = -1                           // the word you are on your way to
let chance = false                         // a random word is wanted as soon as you have arrived
let moved = false                          // until you move, the view fits the city as it grows
let dirty = true, fresh = true             // fresh: the next city is a new one
let rise = null                            // the city going up: { start, seconds, turn }
let reading = false                        // the model has the GPU to itself, unless the view moves
let whole = null                           // the whole picture: { journey, stage, home, flight }
let mouse = null, hover = null, drag = null, renderer, words

const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' })
const plain = ids => words.decode(ids.filter(i => i !== END)).replace(/\n/g, '↵')
const number = n => n.toLocaleString('en')

function trouble(message) {
  const e = $('#trouble')
  e.hidden = !message
  e.textContent = message ?? ''
}

// --- asking for cities ----------------------------------------------------------

function ask(ids, wide = 1, bits = BITS) {
  const { place } = known[name]
  worker.postMessage({ model: name, ticket: ++ticket, context: ids.map(i => place[i]), wide, bits })
  reading = !!ready[name]
  if (reading) status.textContent = `${NAMES[name]} is reading`
}

/** a new phrase, or another model for the same one */
function start(model, what) {
  name = model
  text = what
  $(`#models [value=${model}]`).checked = true
  title()
  try { localStorage.model = model } catch {}
  trouble()
  ticket++
  $('#bar').hidden = true
  if (!known[model]) {
    status.textContent = `Loading ${NAMES[model]}`
    worker.postMessage({ model })          // it can start with the weights right away
    learn(model).then(() => { if (name === model) start(name, text) }, e => { if (name === model) trouble(e.message) })
    return
  }
  const { info } = known[model]
  context = [END, ...words.encode(what.replace(/↵/g, '\n'))].slice(-(info.block - 200))
  steps = []
  pending = -1
  fresh = true
  whole = null
  chance = false
  buttons()
  hide()
  ask(context)
  early = false
  const mine = ticket, idea = IDEAS.indexOf(what)
  if (!ready[model] && idea >= 0) fetchCity('models/', info, idea).then(b => {
    if (!b || !fresh || ticket !== mine) return
    arrive(thaw(b))
    early = true
  })
}

/** the words of a model: enough to look at its cities */
async function learn(model) {
  const info = await fetchInfo('models/', model), { order, color } = await fetchWords('models/', info), place = new Uint16Array(order.length)
  order.forEach((t, i) => { place[t] = i })
  known[model] = { info, order, color, place }
}

worker.onerror = e => trouble(`The app could not start its worker. ${e.message ?? ''}`)
worker.onmessage = ({ data: m }) => {
  if (m.type === 'loading') {
    if (m.model !== name || !known[name]) return
    status.textContent = `Downloading ${NAMES[name]}, ${Math.round(100 * m.part)}% of ${Math.round(known[name].info.download / 1e6)} MB. ${early ? 'Look around until it is ready.' : 'Only this once.'}`
    $('#bar').hidden = false
    $('#bar').value = m.part
  } else if (m.type === 'error') {
    if (m.ticket !== ticket && m.model !== name) return
    $('#bar').hidden = true
    status.textContent = ''
    reading = false
    trouble(m.message)
  } else if (m.type === 'city' && m.ticket === ticket) {
    ready[name] = true
    reading = !m.last
    $('#bar').hidden = true
    if (!early || m.last || pending >= 0) { early = false; arrive(m.city) }
    status.textContent = `${NAMES[name]} read ${number(m.texts)} phrases in ${(m.ms / 1000).toFixed(m.ms < 9950 ? 1 : 0)} s on your GPU${m.last ? '' : ' so far'}`
  }
}

/** a city is ready: the same one in more detail, the one stepped onto, or a new one */
function arrive(next) {
  next.color = known[name].color
  next.most = next.deep.reduce((a, b) => Math.max(a, b), 0)
  next.high = next.top.reduce((a, b) => Math.max(a, b), 0)
  if (whole) {                             // it is for the peak, which you are not looking at now
    whole.journey.stages[whole.journey.last].city = next
    if (whole.stage === whole.journey.last) lookAt(whole.stage)
    return
  }
  if (fresh) {
    const yaw = view?.yaw ?? .62
    view = View.of(next, yaw)
    goal = null
    moved = fresh = false
    if (!calm) rise = { start: performance.now(), seconds: 2.4, turn: 0 }
  } else if (pending >= 0) {
    const w = pending, s = Math.sqrt(city.area[w]), o = [city.rect[4 * w], city.top[w], city.rect[4 * w + 1]]
    steps.push({ city, context, word: w, view: before })
    context = [...context, ...path(city, w)]
    text = plain(context)
    title()
    pending = -1
    moved = false
    for (const v of [view, goal]) if (v) { v.at = v.at.map((a, i) => (a - o[i]) / s); v.away /= s }
  }
  show(next)
  if (!moved) goal = View.of(next, view.yaw, view.pitch)
  buttons()
  if (chance) random()
}

function show(next, lit) {
  city = next
  renderer.set(city, city.color, lit)
  if (rise) renderer.build(risen(city, Math.min((performance.now() - rise.start) / 1000 / rise.seconds, 1)))
  hide()
  dirty = true
}

/** the tokens from the ground to a word */
function path(c, w) {
  const out = [], { order } = known[name]
  for (; w > 0; w = c.par[w]) out.push(order[c.tok[w]])
  return out.reverse()
}

/** the top of every word when part s of the way up: the first words take their time */
function risen(c, s) {
  const t = Math.min(6 * s + Math.max(c.most - 6, 0) * s ** 5, c.most) * (s < 1 ? 1 : Infinity), h = Float32Array.from(c.top)
  if (s >= 1) return h
  for (let w = 1; w < h.length; w++) {
    if (c.deep[w] >= t + 1) h[w] = h[c.par[w]]
    else if (c.deep[w] > t) h[w] = c.bot[w] + (c.top[w] - c.bot[w]) * (t + 1 - c.deep[w])
  }
  return h
}

// --- moving ---------------------------------------------------------------------

function step(w) {
  if (w <= 0 || pending >= 0 || rise || whole || context.length + city.deep[w] >= known[name].info.block - 1) return
  const [x0, z0, x1, z1] = city.rect.subarray(4 * w, 4 * w + 4), s = Math.sqrt(city.area[w])
  chance = false
  pending = w
  before = view.copy()
  goal = new View([(x0 + x1) / 2, city.top[w] + .25 * s, (z0 + z1) / 2], view.yaw, view.pitch, 3.2 * s)
  moved = false
  hide()
  ask([...context, ...path(city, w)], Math.sqrt((x1 - x0) / (z1 - z0)))
}

/** onto a word that the model draws by lot */
function random() {
  if (!city || whole) return
  if (pending >= 0) { chance = true; return }
  if (rise) { rise = null; renderer.build(city.top) }
  step(sample(city, known[name].place[END]))
}

function back() {
  if (whole) return
  chance = false
  if (pending >= 0) {                      // on the way: stay
    pending = -1
    goal = before
    moved = true
    ask(context, city.wide, [12])
  } else if (steps.length) {
    const s = steps.pop(), w = s.word, k = Math.sqrt(s.city.area[w]), o = [s.city.rect[4 * w], s.city.top[w], s.city.rect[4 * w + 1]]
    view.at = view.at.map((a, i) => a * k + o[i])
    view.away *= k
    goal = s.view
    moved = true
    context = s.context
    text = plain(context)
    title()
    rise = null
    show(s.city)
    ask(context, s.city.wide, [12])
  }
  buttons()
}

function reset() {
  if (!city || whole?.flight) return
  goal = whole ? whole.journey.start(view.yaw, .5) : View.of(city)
  moved = !!whole
}

function replay() {
  if (!city || pending >= 0 || whole) return
  rise = { start: performance.now(), seconds: 9, turn: calm ? 0 : .3 }
  hide()
}

async function save() {
  if (!city) return
  const a = document.createElement('a')
  a.href = URL.createObjectURL(await renderer.photo(plain(context).slice(-90), getComputedStyle(phrase).fontFamily))
  a.download = `${plain(context).trim().slice(-40).replace(/[^\p{L}\p{N}]+/gu, '_') || 'city'}.png`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1e4)
}

/** towards what is under the cursor */
function zoom(x, y, factor) {
  if (!view || pending >= 0 || whole?.flight) return
  const [eye, d] = view.ray(x, y, renderer.W / renderer.H), far = hover?.far ?? view.away, p = eye.map((v, i) => v + d[i] * far)
  view.at = view.at.map((v, i) => p[i] + (v - p[i]) / factor)
  view.away /= factor
  if (hover) hover.far /= factor
  goal = null
  moved = dirty = true
}

function turn(x, y) {
  if (!view || whole?.flight) return
  view.yaw -= x * 4
  view.pitch = Math.min(Math.max(view.pitch + y * 3, .03), 1.5)
  if (goal) { goal.yaw = view.yaw; goal.pitch = view.pitch }
  dirty = true
}

// --- the whole picture ------------------------------------------------------------

/** out to the start, with the way to the peak lit up */
function zoomOut() {
  if (whole || !steps.length || pending >= 0) return
  rise = null
  const journey = new Journey([...steps.map(({ city, word, context }) => ({ city, word, context })), { city, word: -1, context }])
  whole = { journey, stage: journey.last, home: (goal ?? view).copy() }
  fly(whole.home, journey.start(view.yaw, .5), 0, 1)
  trail()
  buttons()
}

/** and back in: to the peak, or to a place on the way */
function zoomIn(to = whole?.journey.last) {
  if (!whole || whole.flight) return
  const { journey, home } = whole, peak = to === journey.last, stages = journey.stages.slice(0, to + 1).map(s => ({ ...s }))
  if (!peak) stages[to].word = -1
  whole.journey = new Journey(stages)
  whole.landing = peak ? null : to
  fly(peak ? home : View.of(stages[to].city), view.copy(), 1, 0)
  $('#trail').hidden = true
}

function fly(near, far, from, to) {
  goal = null
  hide()
  whole.flight = { near, far, from, to, start: performance.now(), seconds: calm ? 0 : Math.min(1.2 + .5 * whole.journey.last, 5) }
}

/** show one of the cities on the way */
function lookAt(i) {
  const { journey } = whole
  whole.stage = i
  show(journey.stages[i].city, i < journey.last ? journey.lit(i, known[name].place) : null)
}

function travel(now) {
  const { flight: f, journey } = whole, t = f.seconds ? Math.min(Math.max((now - f.start) / 1000 / f.seconds, 0), 1) : 1
  const { stage, view: v } = journey.between(f.near, f.far, f.from + (f.to - f.from) * t * t * (3 - 2 * t))
  if (stage !== whole.stage) lookAt(stage)
  view = v
  dirty = true
  if (t < 1) return
  whole.flight = null
  if (f.to) return
  const { landing } = whole                // you have arrived
  whole = null
  moved = true
  if (landing !== null) {
    context = steps[landing].context
    steps.length = landing
    text = plain(context)
    title()
    ask(context, city.wide, [12])
  }
  show(city)
  buttons()
}

const odds = p => p > .095 ? `${+(100 * p).toPrecision(2)}%` : `1 in ${number(+(1 / p).toPrecision(2))}`

/** the way as a list, the start at the bottom and the peak on top */
function trail() {
  const { stages } = whole.journey, list = $('#trail ol')
  let chance = 1
  list.replaceChildren(...stages.map((s, i) => {
    const li = document.createElement('li'), b = document.createElement('button'), words = document.createElement('span'), small = document.createElement('small')
    const before = stages[i - 1], p = before ? before.city.area[before.word] : 1
    chance *= p
    b.type = 'button'
    words.textContent = plain(s.context.slice(before?.context.length ?? 0)).trim() || 'The start'
    small.textContent = i ? odds(p) : 'the start'
    b.append(words, small)
    b.onclick = () => zoomIn(i)
    li.append(b)
    return li
  }).reverse())
  $('#trail p').textContent = `The chance of ending up here is ${chance > 1e-15 ? odds(chance) : 'next to nothing'}.`
}

/** the pin at the peak */
function pin() {
  const e = $('#pin'), p = whole && view.project(whole.journey.peak(whole.stage), renderer.W / renderer.H)
  e.hidden = !p
  if (p) e.style.transform = `translate(${p[0] * canvas.clientWidth}px, ${p[1] * canvas.clientHeight}px)`
}

function buttons() {
  $('#whole').hidden = !steps.length
  $('#whole').textContent = whole ? 'Return to the peak' : 'Whole picture'
  $('#back').hidden = !steps.length || !!whole
  $('#random').hidden = $('#replay').hidden = !!whole
  $('#trail').hidden = !whole
  $('#hint').textContent = whole ? 'The lit blocks lead from your first phrase to where you are. Pick any step in the list to go there.'
    : 'Each block is a word that could come next, and wider is likelier. Click one to step onto it.'
}

// --- the cursor -------------------------------------------------------------------

function hide() { hover = null; label.hidden = true; canvas.classList.remove('on-word') }

async function look() {
  if (!mouse || !city || drag?.turned || rise || whole?.flight || pending >= 0) return
  const at = mouse, found = await renderer.pick(view, at.x, at.y)
  if (!found) return
  if (found.city !== city || drag?.turned || pending >= 0 || !mouse) return
  hover = found
  const w = found.word
  canvas.classList.toggle('on-word', w > 0 && !whole)
  label.hidden = w <= 0
  if (w > 0) {
    const p = city.area[w]
    label.children[0].textContent = plain(path(city, w)).slice(-80)
    label.children[1].textContent = `${+(100 * p).toPrecision(2)}% chance that this comes next`
    const { clientX: x, clientY: y } = at, r = label.getBoundingClientRect()
    label.style.transform = `translate(${Math.min(x + 16, innerWidth - r.width - 12)}px, ${y - r.height - 14 < 8 ? y + 20 : y - r.height - 14}px)`
  }
  if (mouse && mouse !== at) look()
}

const spot = e => ({ x: e.clientX / canvas.clientWidth, y: e.clientY / canvas.clientHeight, clientX: e.clientX, clientY: e.clientY })
const fingers = new Map()
canvas.onpointerdown = e => {
  if (e.button) return
  canvas.setPointerCapture(e.pointerId)
  fingers.set(e.pointerId, spot(e))
  drag = { ...spot(e), turned: fingers.size > 1 }
}
canvas.onpointermove = e => {
  const p = spot(e), old = fingers.get(e.pointerId)
  mouse = p
  if (fingers.size === 2 && old) {         // two fingers: zoom
    const other = [...fingers].find(([id]) => id !== e.pointerId)[1], far = (a, b) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
    zoom((p.x + other.x) / 2, (p.y + other.y) / 2, Math.max(far(p, other), 1) / Math.max(far(old, other), 1))
  } else if (drag && old) {
    const m = Math.min(innerWidth, innerHeight)
    if (drag.turned || Math.hypot(p.clientX - drag.clientX, p.clientY - drag.clientY) > 5) {
      turn((p.clientX - drag.clientX) / m, (p.clientY - drag.clientY) / m)
      hide()
      canvas.classList.add('turning')
      drag = { ...p, turned: true }
    }
  }
  if (old) fingers.set(e.pointerId, p)
  else look()
}
canvas.onpointerup = canvas.onpointercancel = async e => {
  const click = e.type === 'pointerup' && drag && !drag.turned && fingers.size === 1
  fingers.delete(e.pointerId)
  canvas.classList.remove('turning')
  if (fingers.size) return
  drag = null
  if (click) {
    const p = spot(e)
    let found
    for (let i = 0; i < 20 && !(found = await renderer.pick(view, p.x, p.y)); i++) await new Promise(r => setTimeout(r, 10))
    if (found?.city === city) step(found.word)
  } else look()
}
canvas.onpointerleave = () => { mouse = null; if (!drag) hide() }
canvas.addEventListener('wheel', e => {
  e.preventDefault()
  const p = spot(e)
  zoom(p.x, p.y, Math.exp(-Math.max(-60, Math.min(60, e.deltaY * (e.deltaMode ? 16 : 1))) * (e.ctrlKey ? .012 : .003)))
}, { passive: false })

// --- the rest of the page -----------------------------------------------------------

/** show the phrase of this city, unless another one is being typed */
function title() {
  history.replaceState(null, '', `#${name}/${encodeURIComponent(text)}`)
  if (document.activeElement === phrase && form.classList.contains('changed')) return
  phrase.value = text
  fit()
  phrase.scrollLeft = phrase.scrollWidth
}

/** the longer the phrase, the smaller its letters */
function fit() { phrase.style.setProperty('--size', `${Math.min(5, 5 * 42 / Math.max(phrase.value.length, 1))}vmin`) }

phrase.oninput = () => { fit(); form.classList.toggle('changed', phrase.value !== text) }
phrase.onkeydown = e => {
  if (e.key === 'Escape') { phrase.value = text; phrase.oninput(); canvas.focus() }
}
form.onsubmit = e => { e.preventDefault(); const what = phrase.value.trimEnd(); phrase.blur(); form.classList.remove('changed'); start(name, what) }
$('#ideas').onclick = e => { if (e.target.matches('button')) { form.classList.remove('changed'); start(name, e.target.textContent) } }
$('#models').onchange = e => start(e.target.value, text)
$('#random').onclick = random
$('#back').onclick = back
$('#replay').onclick = replay
$('#whole').onclick = () => whole ? zoomIn() : zoomOut()
$('#reset').onclick = reset
$('#save').onclick = save
addEventListener('keydown', e => {
  if (e.target.matches('input, button') || e.metaKey || e.ctrlKey || e.altKey) return
  const keys = { f: () => hover && step(hover.word), n: random, u: back, Backspace: back, r: reset, s: save, b: replay, w: () => whole ? zoomIn() : zoomOut(), Escape: () => zoomIn(),
    ArrowLeft: () => turn(-.03, 0), ArrowRight: () => turn(.03, 0), ArrowUp: () => turn(0, .03), ArrowDown: () => turn(0, -.03),
    '+': () => zoom(.5, .5, 1.15), '=': () => zoom(.5, .5, 1.15), '-': () => zoom(.5, .5, 1 / 1.15) }
  if (keys[e.key]) { e.preventDefault(); keys[e.key]() }
})

let last = 0
function tick(now) {
  requestAnimationFrame(tick)
  const dt = Math.min((now - last) / 1000, .1)
  last = now
  if (renderer.resize()) dirty = true
  if (!renderer.after) { renderer.prepare(); return }
  if (!view) return
  if (rise && renderer.flying < 2) {
    const s = (now - rise.start) / 1000 / rise.seconds
    renderer.build(risen(city, Math.min(Math.max(s, 0), 1)))
    if (rise.turn && s < 1) { view.yaw += rise.turn * dt; if (goal) goal.yaw = view.yaw }
    if (s >= 1) { rise = null; look() }
    dirty = true
  }
  if (whole?.flight && renderer.flying < 2) travel(now)
  if (goal) {                              // glide there
    const q = calm ? 1 : 1 - Math.exp(-9 * dt)
    view.at = view.at.map((v, i) => v + (goal.at[i] - v) * q)
    view.away *= (goal.away / view.away) ** q
    view.yaw += (goal.yaw - view.yaw) * q
    view.pitch += (goal.pitch - view.pitch) * q
    if (Math.abs(Math.log(goal.away / view.away)) < .002 && Math.max(...view.at.map((v, i) => Math.abs(goal.at[i] - v))) < .001 * goal.away) {
      goal = null
      look()
    }
    dirty = true
  }
  pin()
  const busy = renderer.flying > 1
  if (dirty || !reading) renderer.frame(view, dirty, reading || !ready[name])
  if (!busy) dirty = false
}

async function main() {
  const [, model, what] = location.hash.match(/^#(\w+)\/(.*)$/) ?? []
  let kept
  try { kept = localStorage.model } catch {}
  let first = 'Once upon a'
  try { if (what) first = decodeURIComponent(what) } catch {}
  const chosen = NAMES[model] ? model : NAMES[kept] ? kept : 'tinystories'
  $(`#models [value=${chosen}]`).checked = true
  phrase.value = first
  fit()
  if (navigator.gpu) worker.postMessage({ model: chosen })       // all of this side by side
  const learning = learn(chosen), reading = Tokenizer.load('merges.txt')
  learning.catch(() => {})                 // start() tries again and says what is wrong
  renderer = await Renderer.start(canvas).catch(e => { console.error(e); return null })
  document.body.classList.toggle('stuck', !renderer)
  if (!renderer) return trouble('This page runs the language model on your own GPU, and this browser does not offer it one. Open the page in a current Chrome, Edge or Safari 26, with hardware acceleration turned on.')
  renderer.device.lost.then(e => trouble(`The GPU stopped drawing. Reload the page to start again. ${e.message}`))
  words = await reading
  await learning.catch(() => {})
  start(chosen, first)
  requestAnimationFrame(tick)
}

main().catch(e => { console.error(e); trouble(e.message) })

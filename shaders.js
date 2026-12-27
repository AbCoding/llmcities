// The picture: rays against a height map. A port of the kernels in llm_cities.py.

export const GRID = 4096                   // the height map is GRID x GRID
export const LEVELS = 13                   // and its pyramid has this many levels
export const SLAB = .1

/** the plots, drawn from above: every point of the ground gets the last word built there */
export const PLOTS = `
@vertex fn vertex(@builtin(vertex_index) i: u32, @location(0) r: vec4f, @location(1) w: u32) -> Out {
  let p = select(r.xy, r.zw, vec2u(i & 1, i >> 1) == vec2u(1));
  return Out(vec4f(p.x * 2 - 1, 1 - p.y * 2, 0, 1), w);
}
struct Out { @builtin(position) at: vec4f, @location(0) @interpolate(flat, either) w: u32 }
@fragment fn fragment(o: Out) -> @location(0) u32 { return o.w; }`

export const HEIGHT = `
@group(0) @binding(0) var grid: texture_2d<u32>;
@group(0) @binding(1) var<storage, read> now: array<f32>;
@group(0) @binding(2) var out: texture_storage_2d<r32float, write>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3u) {
  textureStore(out, g.xy, vec4f(now[textureLoad(grid, g.xy, 0).x]));
}`

/** the highest point of every 2x2 square */
export const PYRAMID = `
@group(0) @binding(0) var fine: texture_2d<f32>;
@group(0) @binding(1) var out: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = g.xy * 2;
  let a = max(textureLoad(fine, p, 0).x, textureLoad(fine, p + vec2u(1, 0), 0).x);
  let b = max(textureLoad(fine, p + vec2u(0, 1), 0).x, textureLoad(fine, p + vec2u(1, 1), 0).x);
  textureStore(out, g.xy, vec4f(max(a, b)));
}`

const VIEW = `
struct View {
  eye: vec3f, wide: f32,
  F: vec3f, roof: f32,
  X: vec3f, pixel: f32,                    // X and Y span the picture, pixel is the size of one at distance 1
  Y: vec3f, lens: f32,
  light: vec3f, focus: f32,
  size: vec2f, first: u32, reach: f32,     // reach: how far the light goes over the floor
  cursor: vec2f, spare: vec2f,
}
struct Word { rect: vec4f, color: vec3f, bot: f32, par: i32 }
@group(0) @binding(0) var<uniform> U: View;
@group(0) @binding(1) var grid: texture_2d<u32>;
@group(0) @binding(2) var peaks: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> words: array<Word>;
@group(0) @binding(4) var<storage, read> now: array<f32>;

const N = ${GRID}.;
const PI = 3.14159265;
const SLAB = ${SLAB};
const LIFT = 1e-4;                         // how far a new ray starts from the surface
struct Hit { t: f32, face: i32 }           // face 0: roof, 1 and 2: walls, 3: floor, -1: nothing

fn trace(p0: vec3f, d0: vec3f) -> Hit {
  let g = vec3f(N / U.wide, 1, N * U.wide);
  let p = p0 * g;
  var d = d0 * g;
  d = select(d, vec3f(1e-9), abs(d) < vec3f(1e-9));
  let a = (vec3f(0, -SLAB, 0) - p) / d;
  let b = (vec3f(N, U.roof, N) - p) / d;
  let near = min(a, b); let far = max(a, b);
  var t0 = 0.; var face = 0;
  if (near.x > t0) { t0 = near.x; face = 1; }
  if (near.z > t0) { t0 = near.z; face = 2; }
  if (near.y > t0) { t0 = near.y; face = 0; }
  let t1 = min(far.x, min(far.y, far.z)) - t0;
  if (t1 <= 0) { return Hit(-1, -1); }
  let q = p + t0 * d;                      // from here on, t counts from where the ray comes in
  let e = 4e-3 / max(max(abs(d.x), abs(d.z)), 1.);       // a nudge across the line between two cells
  let ahead = vec2i(i32(d.x > 0), i32(d.z > 0));
  var t = 0.; var l = ${LEVELS - 1};
  for (var i = 0; i < 700 && t < t1; i++) {
    let c = clamp(vec2i(q.xz + (t + e) * d.xz), vec2i(0), vec2i(${GRID - 1})) >> vec2u(u32(l));
    let side = (vec2f((c + ahead) << vec2u(u32(l))) - q.xz) / d.xz;
    let out = max(min(min(side.x, side.y), t1), t + e * .5);
    let h = textureLoad(peaks, c, l).x;
    let y0 = q.y + t * d.y;
    if (min(y0, q.y + out * d.y) >= h) {   // over everything here: on to the next square
      face = select(2, 1, side.x < side.y);
      t = out;
      l = min(l + 1, ${LEVELS - 1});
    } else if (l > 0) {
      l--;
    } else if (y0 < h) {
      return Hit(t0 + t, face);
    } else {
      return Hit(t0 + (h - q.y) / d.y, 0);
    }
  }
  return Hit(-1, -1);
}

fn meet(p: vec3f, d: vec3f) -> Hit {
  let h = trace(p, d);
  if (h.face < 0 && d.y < 0) {
    let t = (-SLAB - p.y) / d.y;
    if (t > 0) { return Hit(t, 3); }
  }
  return h;
}

/** the direction a face looks in */
fn facing(face: i32, d: vec3f) -> vec3f {
  if (face == 1) { return vec3f(-sign(d.x), 0, 0); }
  if (face == 2) { return vec3f(0, 0, -sign(d.z)); }
  return vec3f(0, 1, 0);
}

fn word_at(p: vec3f, g: vec3f, face: i32) -> i32 {
  let c = vec2i(vec2f(p.x / U.wide - g.x * 2e-5, p.z * U.wide - g.z * 2e-5) * N);
  var w = i32(textureLoad(grid, clamp(c, vec2i(0), vec2i(${GRID - 1})), 0).x);
  for (var i = 0; i < 200; i++) {          // the walls show every word they are made of
    if (words[w].par < 0) { break; }
    if (face == 0) { if (now[w] > words[w].bot) { break; } } else if (p.y >= words[w].bot) { break; }
    w = words[w].par;
  }
  return w;
}

fn paint(w: i32, face: i32) -> vec3f { return select(words[max(w, 0)].color, vec3f(.062, .061, .088), face == 3); }

fn edge(d: f32, b: f32) -> f32 { return max(1 - d / b, 0.); }

/** the surface direction, turned outwards near the edges of the block */
fn normal(p: vec3f, g: vec3f, face: i32, w: i32, pixel: f32) -> vec3f {
  if (face == 3) { return g; }
  let r = words[w].rect; let bot = words[w].bot; let high = now[w] - bot;
  var b = min(.009, .16 * min(r.z - r.x, r.w - r.y));
  if (high > 0) { b = min(b, .22 * high); }
  if (b <= 1e-6) { return g; }
  let k = .85 * min(b / pixel, 1.);        // too small to see: leave it flat
  var n = g;
  if (face != 1) { n.x += k * (edge(r.z - p.x, b) - edge(p.x - r.x, b)); }
  if (face != 2) { n.z += k * (edge(r.w - p.z, b) - edge(p.z - r.y, b)); }
  if (face != 0) { n.y += k * (edge(now[w] - p.y, b) - .7 * edge(p.y - bot, b)); }
  return normalize(n);
}

fn fade(p: vec3f) -> f32 {
  let q = (p.xz - .5) / U.reach;
  return exp(-dot(q, q) / 2.2);
}

// Light: a warm sun with a soft edge, a cool sky, and light bounced off other blocks.
const SUN = vec3f(1, .85, .66) * 3.4;
const SUN_SIZE = .07;
const BACK = vec3f(.040, .040, .066);

var<private> seed: u32;
fn rand() -> f32 {
  seed = seed * 747796405u + 2891336453u;
  let v = ((seed >> ((seed >> 28) + 4)) ^ seed) * 277803737u;
  return f32(((v >> 22) ^ v) >> 8) / 16777216.;
}
`

/** a simple picture for while the view moves: two samples of every pixel */
export const QUICK = VIEW + `
@group(0) @binding(5) var<storage, read_write> image: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = vec2u(U.size);
  if (any(g.xy >= size)) { return; }
  var sum = vec3f();
  for (var i = 0; i < 2; i++) {
    let at = (vec2f(g.xy) + select(vec2f(.75, .25), vec2f(.25, .75), i == 0)) / U.size;
    let d = U.F + (at.x - .5) * U.X + (.5 - at.y) * U.Y;
    let h = meet(U.eye, d);
    if (h.face < 0) { sum += BACK; continue; }
    let p = U.eye + h.t * d; let f = facing(h.face, d);
    var w = 0;
    if (h.face < 3) { w = word_at(p, f, h.face); }
    let n = normal(p, f, h.face, w, h.t * U.pixel);
    var sun = max(dot(n, U.light), 0.);
    if (sun > 0 && meet(p + f * LIFT, U.light).face >= 0) { sun = 0; }
    var c = paint(w, h.face) * (SUN * sun + vec3f(.30, .32, .50) * (.55 + .45 * n.y));
    if (h.face == 3) { c = mix(BACK, c, fade(p)); }
    sum += c;
  }
  image[g.y * size.x + g.x] = vec4f(sum / 2, 1);
}`

/** one more sample of every pixel, with everything: soft shadows, bounced light, reflections */
export const EXPOSE = VIEW + `
@group(0) @binding(5) var<storage, read_write> lit: array<vec4f>;        // light that falls on the surface
@group(0) @binding(6) var<storage, read_write> extra: array<vec4f>;      // reflections, and all without a color of its own
@group(0) @binding(7) var<storage, read_write> albedo: array<vec4f>;     // the color it has
@group(0) @binding(8) var<storage, read_write> guide: array<vec4f>;      // surface direction, distance
@group(0) @binding(9) var<storage, read_write> full: array<vec4f>;       // all of it together

fn sky(d: vec3f) -> vec3f {
  let h = pow(max(d.y, 0.), .6);
  let g = pow(max(dot(d, U.light), 0.), 6.) * .5;
  let b = max(-dot(d.xz, U.light.xz), 0.) * (1 - h) * .34;       // a rim light from the other side
  return vec3f(.13, .12, .22) + vec3f(.24, .33, .56) * h + vec3f(1, .8, .6) * g + vec3f(1.1, .6, 1.2) * b;
}

/** the direction at cosine c from n, turned by the angle a */
fn around(n: vec3f, a: f32, c: f32) -> vec3f {
  let s = sqrt(max(1 - c * c, 0.));
  var u = vec3f(0, -n.z, n.y);
  if (abs(n.y) < .9) { u = vec3f(n.z, 0, -n.x); }
  u = normalize(u);
  return c * n + s * cos(a) * u + s * sin(a) * cross(n, u);
}

/** the light that comes back along a ray, with one simple bounce */
fn seen(p: vec3f, d: vec3f) -> vec3f {
  let h = meet(p, d);
  if (h.face < 0) { return sky(d); }
  let q = p + h.t * d; let f = facing(h.face, d);
  var w = 0;
  if (h.face < 3) { w = word_at(q, f, h.face); }
  var sun = max(dot(f, U.light), 0.);
  if (sun > 0 && meet(q + f * LIFT, U.light).face >= 0) { sun = 0; }
  return paint(w, h.face) * (SUN * sun + vec3f(.26, .28, .42) * (.5 + .5 * f.y));
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = vec2u(U.size);
  if (any(g.xy >= size)) { return; }
  let i = g.y * size.x + g.x;
  seed = (i + 1) * 2654435761u + U.first * 97003u;
  rand();
  if (U.first == 0) { lit[i] = vec4f(); extra[i] = vec4f(); albedo[i] = vec4f(); guide[i] = vec4f(); full[i] = vec4f(); }
  let at = (vec2f(g.xy) + vec2f(rand(), rand())) / U.size;
  var d = U.F + (at.x - .5) * U.X + (.5 - at.y) * U.Y;
  var eye = U.eye;
  if (U.lens > 0) {                        // a real lens: only one distance is perfectly sharp
    let r = U.lens * sqrt(rand()); let a = rand() * 2 * PI;
    let o = r * (cos(a) * normalize(U.X) + sin(a) * normalize(U.Y));
    eye += o; d -= o / U.focus;
  }
  let h = meet(eye, d);
  if (h.face < 0) {
    extra[i] += vec4f(BACK, 0); full[i] += vec4f(BACK, 0); guide[i] += vec4f(0, 0, 0, 50);
    return;
  }
  let p = eye + h.t * d; let f = facing(h.face, d);
  var w = 0;
  if (h.face < 3) { w = word_at(p, f, h.face); }
  let n = normal(p, f, h.face, w, h.t * U.pixel);
  let o = p + f * LIFT;
  var far = 1.;
  if (h.face == 3) { far = fade(p); }
  // the sun, from a random point of its disc
  let a1 = rand() * 2 * PI;
  let l = around(U.light, a1, 1 - rand() * SUN_SIZE * SUN_SIZE / 2);
  let clear = dot(n, l) > 0 && dot(f, l) > 0 && meet(o, l).face < 0;
  let sun = select(0., dot(n, l), clear);
  // everything else, from a random direction
  let a2 = rand() * 2 * PI;
  var q = around(n, a2, sqrt(rand()));
  q -= 2 * min(dot(q, f), 0.) * f;
  let light = far * (SUN * sun + seen(o, q));
  var more = (1 - far) * BACK;
  // the satin: a blurred reflection, stronger at a glancing angle
  let v = normalize(d); let c = max(-dot(v, n), 0.);
  let fr = .04 + select(.5, .75, h.face == 3) * pow(1 - c, 5.);
  let chance = clamp(fr * 5, .25, 1.);
  if (rand() < chance) {
    let a3 = rand() * 2 * PI;
    let r = around(normalize(v + 2 * c * n), a3, 1 - rand() * select(.05, .004, h.face == 3));
    if (dot(r, f) > 0) { more += far * fr / chance * min(seen(o, r), vec3f(4)); }
  }
  if (clear) { more += pow(max(dot(normalize(l - v), n), 0.), 90.) * .32 * far * SUN; }       // the sun's own highlight
  let color = paint(w, h.face);
  albedo[i] += vec4f(color, 0);
  lit[i] += vec4f(light, 0);
  extra[i] += vec4f(more, 0);
  full[i] += vec4f(light * color + more, 0);
  guide[i] += vec4f(n, h.t);
}`

/** what is under the cursor */
export const PICK = VIEW + `
@group(0) @binding(5) var<storage, read_write> found: array<vec4f>;
@compute @workgroup_size(1) fn main() {
  let d = U.F + (U.cursor.x - .5) * U.X + (.5 - U.cursor.y) * U.Y;
  let h = meet(U.eye, d);
  var w = -1;
  if (h.face >= 0 && h.face < 3) { let f = facing(h.face, d); w = word_at(U.eye + h.t * d, f, h.face); }
  found[0] = vec4f(f32(w), h.t, f32(h.face), 0);
}`

const PASS = `
struct Pass {
  size: vec2u, step: i32, more: u32,       // more: smooth the reflections too
  scale: f32, tight: f32, blend: f32, one: f32,       // scale: of what comes in, one: 1 / samples, blend: from quick to image
}
@group(0) @binding(0) var<uniform> U: Pass;`

/** a blur that stops at edges: it evens out what is left of the noise */
export const SMOOTH = PASS + `
@group(0) @binding(1) var<storage, read> guide: array<vec4f>;
@group(0) @binding(2) var<storage, read> lit: array<vec4f>;
@group(0) @binding(3) var<storage, read> extra: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> lit2: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> extra2: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= U.size)) { return; }
  let i = g.y * U.size.x + g.x;
  let n = guide[i] * U.one;
  let a = lit[i] * U.scale; let b = extra[i] * U.scale;
  let la = dot(a.xyz, vec3f(1)); let lb = dot(b.xyz, vec3f(1));
  var sa = vec4f(); var sb = vec4f(); var ta = 0.; var tb = 0.;
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let p = vec2i(g.xy) + vec2i(x, y) * U.step;
      if (any(p < vec2i(0)) || any(p >= vec2i(U.size))) { continue; }
      let j = u32(p.y) * U.size.x + u32(p.x);
      let m = guide[j] * U.one;
      let c = dot(n.xyz, m.xyz);
      if (c <= .5 && (x != 0 || y != 0)) { continue; }
      let k = f32((3 - abs(x)) * (3 - abs(y))) * pow(clamp(c, 1e-3, 1.), 24.) + 1e-30;
      let far = abs(n.w - m.w) / (.004 * n.w * f32(U.step) + 1e-6);
      let v = lit[j] * U.scale;
      let q = k * exp(-far - abs(dot(v.xyz, vec3f(1)) - la) / (U.tight * (la + .3)));
      sa += q * v; ta += q;
      if (U.more > 0) {
        let e = extra[j] * U.scale;
        let r = k * exp(-far - abs(dot(e.xyz, vec3f(1)) - lb) / (U.tight * (lb + .3)));
        sb += r * e; tb += r;
      }
    }
  }
  lit2[i] = select(a, sa / ta, ta > 0);
  extra2[i] = select(b, sb / tb, tb > 0);
}`

/** light and color together again */
export const JOIN = PASS + `
@group(0) @binding(1) var<storage, read> lit: array<vec4f>;
@group(0) @binding(2) var<storage, read> extra: array<vec4f>;
@group(0) @binding(3) var<storage, read> albedo: array<vec4f>;
@group(0) @binding(4) var<storage, read> full: array<vec4f>;
@group(0) @binding(5) var<storage, read> lit0: array<vec4f>;
@group(0) @binding(6) var<storage, read> extra0: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> image: array<vec4f>;
fn top(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= U.size)) { return; }
  let i = g.y * U.size.x + g.x; let s = U.one;
  let color = albedo[i].xyz * s; let all = full[i].xyz * s;
  // where light and color change together, at the edges of blocks, take the picture as it is
  let mixed = top(abs(all - lit0[i].xyz * s * color - extra0[i].xyz * s)) / (top(all) + .02);
  image[i] = vec4f(mix(lit[i].xyz * color + extra[i].xyz, all, clamp((mixed - .01) / .04, 0., 1.)), 1);
}`

/** the glow: bright parts, small and blurred twice as wide in one direction and then the other */
export const GLOW = PASS + `
@group(0) @binding(1) var<storage, read> quick: array<vec4f>;
@group(0) @binding(2) var<storage, read> image: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> near: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> wide: array<vec4f>;
override K: u32;
fn small() -> vec2u { return vec2u(U.size / K); }
fn gauss(x: i32, s: f32) -> f32 { return exp(-f32(x * x) / (2 * s * s)) / (s * 2.5066); }
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) g: vec3u) {
  let n = small();
  if (any(g.xy >= n)) { return; }
  var a = vec3f(); var b = vec3f();
  for (var x = -28; x <= 28; x++) {
    let u = u32(clamp(i32(g.x) + x, 0, i32(n.x) - 1));
    let j = (g.y * K + K / 2) * U.size.x + u * K + K / 2;
    let v = max(mix(quick[j].xyz, image[j].xyz, U.blend) - 1.1, vec3f(0));
    a += v * gauss(x, 3.5); b += v * gauss(x, 10.);
  }
  near[g.y * n.x + g.x] = vec4f(a, 0); wide[g.y * n.x + g.x] = vec4f(b, 0);
}`

export const GLOW2 = PASS + `
@group(0) @binding(1) var<storage, read> near: array<vec4f>;
@group(0) @binding(2) var<storage, read> wide: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> glow: array<vec4f>;
override K: u32;
fn gauss(x: i32, s: f32) -> f32 { return exp(-f32(x * x) / (2 * s * s)) / (s * 2.5066); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = U.size / K;
  if (any(g.xy >= n)) { return; }
  var s = vec4f();
  for (var y = -28; y <= 28; y++) {
    let j = u32(clamp(i32(g.y) + y, 0, i32(n.y) - 1)) * n.x + g.x;
    s += near[j] * gauss(y, 3.5) + .6 * wide[j] * gauss(y, 10.);
  }
  glow[g.y * n.x + g.x] = s;
}`

/** add the glow, darken the corners, and squeeze the light into what a screen can show */
export const FILM = PASS + `
@group(0) @binding(1) var<storage, read> quick: array<vec4f>;
@group(0) @binding(2) var<storage, read> image: array<vec4f>;
@group(0) @binding(3) var<storage, read> glow: array<vec4f>;
override K: u32;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1) * 4 - 1, f32(i >> 1) * 4 - 1, 0, 1);
}
@fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let p = min(vec2u(at.xy), U.size - 1); let i = p.y * U.size.x + p.x;
  let n = U.size / K;
  let q = clamp(at.xy / f32(K) - .5, vec2f(0), vec2f(n) - 1.001);
  let a = vec2u(q); let r = q - vec2f(a); let j = a.y * n.x + a.x;
  let halo = mix(mix(glow[j], glow[j + 1], r.x), mix(glow[j + n.x], glow[j + n.x + 1], r.x), r.y).xyz;
  let e = 2 * at.xy / vec2f(U.size) - 1;
  let dark = 1 - .18 * clamp(dot(e, e) - .5, 0., 1.5);
  let c = max(mix(quick[i].xyz, image[i].xyz, U.blend) + .10 * halo, vec3f(0)) * .30 * dark;
  let l = dot(c, vec3f(.2126, .7152, .0722));
  let v = max(l + (c - l) * (.94 - .22 * clamp(l - .25, 0., 1.)), vec3f(0));       // strong light washes color out
  let s = min(v * (2.51 * v + .03) / (v * (2.43 * v + .59) + .14), vec3f(1));      // the ACES film curve
  let srgb = select(12.92 * s, 1.055 * pow(s, vec3f(1 / 2.4)) - .055, s > vec3f(.0031308));
  let grain = fract(52.9829189 * fract(dot(at.xy, vec2f(.06711056, .00583715)))) - .5;       // hides the steps in dark gradients
  return vec4f(srgb + grain / 255, 1);
}`

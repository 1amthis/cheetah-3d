// Turning. The clips all move straight ahead. Here the ground path itself is bent: every part of the body has a place along the path, and is set down there, turned with the path.
// A foot that stands keeps its place on the path while the body moves on, so it stays where it is on the ground, on any curve, without any correction afterwards.
// On top of that: the lean into the curve with the legs solved again under the leaning trunk, the head (which way it looks is decided in life.js), and the tail that swings.
const SOFT = .05, LOW = .05, SHARP = 3, DS = .02, KEEP = 1024, G = 9.81, { sin, cos, abs, min, max, atan, exp, sqrt, hypot, sign } = Math;
const clamp = (x, a, b) => x < a ? a : x > b ? b : x, smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); }, turnOf = a => { a = (a + Math.PI) % (2 * Math.PI); return (a < 0 ? a + 2 * Math.PI : a) - Math.PI; };
const TRUNK = ['pelvis', 'l1', 'l2', 'l3', 'l4', 't1', 'thorax', 'neck1', 'neck2', 'neck3', 'head'], MIDDLE = { pelvis: -.06, thorax: .10, head: .05 };      // the turn of a bone is read off the path at its middle, not at its joint
const LEVEL = { neck1: .75, neck2: .5, neck3: .28, head: .12 }, LOOK = { neck1: [.22, 0], neck2: [.48, .10], neck3: [.74, .30], head: [0, 1] }, NOD = { neck1: .12, neck2: .30, neck3: .55, head: 1 }, SINK = { neck1: -24, neck2: -22, neck3: -20, head: 0 };      // the head stays level while the trunk leans; how much of a turn of the neck and of the head each part has made; the same for looking up and down; the neck of a walk with the head low, degrees
const LEGS = [['f', 'L'], ['f', 'R'], ['h', 'L'], ['h', 'R']].map(([k, s]) => ({ k, up: (k === 'f' ? 'arm' : 'fem') + s, low: (k === 'f' ? 'fore' : 'tib') + s, foot: (k === 'f' ? 'carp' : 'meta') + s, paw: (k === 'f' ? 'fpaw' : 'hpaw') + s, toes: [0, 1, 2, 3].map(i => (k === 'f' ? 'ftoe' : 'htoe') + i + s), scap: k === 'f' ? 'scap' + s : null }));
const RAISE = [30, 32, 35, 38, 40, 38, 36, 36, 38, 40].map(a => a * Math.PI / 180);                                                                                 // the tail in a tight, slow turn: lifted, and its end still curved upward
export const LIMIT = { walk: 1, trot: 1 / 6, gallop: 1 / 25, stalk: 1 / 4 };                                                                                   // sharpest curves, 1/m
export class Steer {
  constructor(bones, place) {
    this.place = place; this.bones = bones; this.n = bones.length; this.ix = Object.fromEntries(bones.map((b, i) => [b.name, i])); this.par = bones.map(b => bones.indexOf(b.parent)); this.D = bones.map(() => new Float64Array(9)); this.P = new Float64Array(3 * this.n); this.Q = new Float64Array(3 * this.n);
    this.trunk = TRUNK.map(n => this.ix[n]); this.tail = bones.map((b, i) => /^tail\d/.test(b.name) ? i : -1).filter(i => i >= 0).sort((a, b) => +bones[a].name.slice(4) - +bones[b].name.slice(4)); this.legs = LEGS.map(l => ({ ...l, up: this.ix[l.up], low: this.ix[l.low], foot: this.ix[l.foot], paw: this.ix[l.paw], toes: l.toes.map(n => this.ix[n]), scap: l.scap && this.ix[l.scap] }));
    const done = new Set([...this.trunk, ...this.tail, ...this.legs.flatMap(l => [l.up, l.low, l.foot, l.paw, ...l.toes, l.scap].filter(i => i !== null))]); this.others = bones.map((b, i) => i).filter(i => !done.has(i));      // ears, eyes, lids, jaw go with their parent
    this.px = new Float64Array(KEEP); this.py = new Float64Array(KEEP); this.ph = new Float64Array(KEEP); this.pk = new Float64Array(KEEP); this.want = 0; this.miss = [0, 0, 0, 0]; this.lean = 0; this.leanV = 0; this.look = this.neck = this.nod = this.low = 0; this.lookTo = null; this.headLow = 0; this.twitch = new Float64Array(10); this.flip = new Float64Array(10); this.curl = this.curlV = 0; this.front = .4; this.speed = 0; this.A = new Float64Array(this.tail.length); this.E = new Float64Array(this.tail.length); this.a = this.av = this.e = this.ev = 0; this.reset();
  }
  // ---- the path: samples every 2 cm, from behind the tail to a little way ahead of the forefeet. What is already laid down never changes
  reset() { const p = this.place; this.s = 4; this.end = 0; this.px[0] = p.x - 4 * cos(p.heading); this.py[0] = p.y - 4 * sin(p.heading); this.ph[0] = p.heading; this.pk[0] = 0; const w = this.want; this.want = 0; this.lay(this.s + .9); this.want = w; this.last = { ...p }; }
  lay(to, sharp = SHARP) {                                        // sharp: how fast the curve may tighten, 1/m per metre
    while (this.end * DS < to) { const i = this.end % KEEP, j = (this.end + 1) % KEEP, d = this.want - this.pk[i], k = this.pk[i] + clamp(d, -sharp * DS, sharp * DS), h = this.ph[i] + k * DS; this.px[j] = this.px[i] + cos(this.ph[i] + k * DS / 2) * DS; this.py[j] = this.py[i] + sin(this.ph[i] + k * DS / 2) * DS; this.ph[j] = h; this.pk[j] = k; this.end++; } }
  at(s, o) { const x = clamp(s / DS, max(0, this.end - KEEP + 2), this.end - 1e-6), i = Math.floor(x), f = x - i, a = i % KEEP, b = (i + 1) % KEEP, over = s - x * DS; o.h = this.ph[a] + (this.ph[b] - this.ph[a]) * f; o.x = this.px[a] + (this.px[b] - this.px[a]) * f; o.y = this.py[a] + (this.py[b] - this.py[a]) * f; o.k = this.pk[b]; if (over) { o.x += over * cos(o.h); o.y += over * sin(o.h); } return o; }
  get tip() { return this.at(this.end * DS, {}); }
  go(d, dt) {                                                 // the body moves on by d metres
    const p = this.place, l = this.last; if (p.x !== l.x || p.y !== l.y || p.heading !== l.heading) this.reset(); this.s += d; if (dt > 0) this.speed += (d / dt - this.speed) * (1 - exp(-dt / .12)); const v = max(0, this.speed); this.lay(this.s + .75 + .13 * max(0, v - .8), SHARP / (1 + .06 * v * v)); const o = this.at(this.s, this.o1 ??= {}); p.x = o.x; p.y = o.y; p.heading = o.h; Object.assign(this.last, p); }
  loosen() { this.end = min(this.end, Math.ceil((this.s + max(.40, this.front) + .06) / DS)); }                                                                    // for an animal that stands: only the ground as far as its forefeet is settled
  toward(limit, h) { const e = this.tip, a = turnOf(h - e.h), v = max(0, this.speed), m = sqrt(1.4 * SHARP / (1 + .06 * v * v) * abs(a)); return this.want = sign(a) * min(limit, m); }                      // the curve that leads into a direction and ends straight
  curve(limit, x, y) { const e = this.tip, dx = x - e.x, dy = y - e.y, r = hypot(dx, dy), a = turnOf(Math.atan2(dy, dx) - e.h); return this.want = clamp(abs(a) > 2 ? sign(a) * limit : 2 * sin(a) / max(r, .5), -limit, limit); }                     // the curve that leads from the end of the path to a point of the plain
  // seen from the chest, to the left: the way ahead into the curve, and the direction it was told to look in
  get ahead() { return clamp(turnOf(this.tip.h - this.at(this.s + .35, this.o2 ??= {}).h) + this.want * max(0, this.speed) * .35, -.75, .75); }
  get toLook() { return turnOf(this.lookTo - this.at(this.s + .35, this.o2 ??= {}).h); }
  // ---- what follows the path with its own inertia
  live(dt) {
    if (!(dt > 0)) return; dt = min(dt, .1); const n = Math.ceil(dt / .009), h = dt / n, v = max(0, this.speed), o = this.o2 ??= {}; let k = 0; for (let i = 0; i < 6; i++) k += this.at(this.s + .06 * i * v, o).k / 6;
    const to = clamp(atan(v * v * k / G), -.62, .62), run = smooth(4, 9, v), curl = smooth(.5, .72, max(abs(k), abs(this.at(this.s, o).k))) * smooth(.1, .4, v) * (1 - smooth(1.4, 2.4, v));
    for (let i = 0; i < n; i++) {
      const w = 9; this.leanV += (w * w * (to - this.lean) - 2 * w * this.leanV) * h; this.lean += this.leanV * h; const c = 2.8; this.curlV += (c * c * (curl - this.curl) - 2 * c * this.curlV) * h; this.curl += this.curlV * h;
      const at = run * clamp(.35 * this.lean + .62 * this.leanV, -1.25, 1.25), et = run * clamp(.5 * abs(this.lean) + .55 * abs(this.leanV), 0, 1.1), z = 8.5; this.av += (z * z * (at - this.a) - 2 * .55 * z * this.av) * h; this.a += this.av * h; this.ev += (z * z * (et - this.e) - 2 * .75 * z * this.ev) * h; this.e += this.ev * h;
      let a = this.a, e = this.e; for (let j = 0; j < this.A.length; j++) { const f = 1 - exp(-h / .016); a = this.A[j] += (a - this.A[j]) * f; e = this.E[j] += (e - this.E[j]) * f; }
    }
  }
  turn(D, h, r) { const c = cos(h), s = sin(h), C = cos(r), S = sin(r); D[0] = c; D[1] = -s * C; D[2] = -s * S; D[3] = s; D[4] = c * C; D[5] = c * S; D[6] = 0; D[7] = -S; D[8] = C; }      // a lean to the left by r, then a turn to the left by h
  tilt(d, e) { if (!e) return; const c = cos(e), s = sin(e); for (let r = 0; r < 9; r += 3) { const a = d[r], b = d[r + 2]; d[r] = a * c - b * s; d[r + 2] = a * s + b * c; } }                      // then the front down and the back up by e
  child(i, p, D) { const P = this.P, Q = this.Q, a = P[3 * i] - P[3 * p], b = P[3 * i + 1] - P[3 * p + 1], c = P[3 * i + 2] - P[3 * p + 2]; Q[3 * i] = Q[3 * p] + D[0] * a + D[1] * b + D[2] * c; Q[3 * i + 1] = Q[3 * p + 1] + D[3] * a + D[4] * b + D[5] * c; Q[3 * i + 2] = Q[3 * p + 2] + D[6] * a + D[7] * b + D[8] * c; }
  put(j, x, y, z) { const o = this.at(this.s + x, this.o3 ??= {}), Q = this.Q; Q[j] = o.x - sin(o.h) * y - this.place.x; Q[j + 1] = o.y + cos(o.h) * y - this.place.y; Q[j + 2] = z; return o.h; }
  // ---- sets the bones, which stand straight ahead at the origin, onto the path
  bend(tail = true) {
    const { bones, ix, P, Q, D, lean } = this, CL = cos(lean), SL = sin(lean), o = this.o4 ??= {}, low = LOW * abs(SL); for (let i = 0; i < this.n; i++) { const e = bones[i].matrixWorld.elements; P[3 * i] = e[12]; P[3 * i + 1] = e[13]; P[3 * i + 2] = e[14]; }
    let last = -1; for (const i of this.trunk) {
      const name = bones[i].name, x = P[3 * i] + (MIDDLE[name] ?? .035), neck = name in LEVEL; if (neck && last === ix.thorax) this.chest = this.at(this.s + P[3 * last] + .10, o).h;
      const h = neck ? this.chest + LOOK[name][0] * this.neck + LOOK[name][1] * (name === 'head' ? this.look : this.look - this.neck) : this.at(this.s + x, o).h; this.turn(D[i], h, lean * (LEVEL[name] ?? 1)); if (neck) this.tilt(D[i], -NOD[name] * this.nod - SINK[name] * this.low * Math.PI / 180);
      if (last < 0) this.put(3 * i, P[3 * i], P[3 * i + 1] * CL + P[3 * i + 2] * SL, P[3 * i + 2] * CL - P[3 * i + 1] * SL - low); else this.child(i, last, D[last]); last = i;
    }
    // the tail lies along the path the animal came on, and swings on top of that
    last = ix.pelvis; for (let j = 0; j < this.tail.length; j++) { const i = this.tail[j], part = .30 + .70 * j / (this.tail.length - 1); this.child(i, last, D[last]); const h = this.at(this.s + P[3 * i] - .03, o).h, a = this.A[j] * part, e = this.E[j] * part; this.turn(D[i], h + (tail ? a : 0) + this.twitch[j], lean * (1 - .6 * part)); this.tilt(D[i], (tail ? e : 0) + this.curl * RAISE[j] + this.flip[j]); last = i; }
    this.front = max(...this.legs.map(l => P[3 * l.toes[0]]));
    // legs: the paw goes to its place on the path, the shoulder or hip to its place on the trunk, and the two long bones between them are solved again
    this.legs.forEach((l, q) => {
      const body = l.scap === null ? ix.pelvis : ix.thorax; if (l.scap !== null) { D[l.scap].set(D[body]); this.child(l.scap, body, D[body]); this.child(l.up, l.scap, D[body]); } else this.child(l.up, body, D[body]);
      const t = l.toes[0], x = P[3 * t], y = P[3 * t + 1], z = P[3 * t + 2], up = max(0, z - .0205), w = smooth(.004, .14, up), h = this.put(3 * t, x, y + w * (y * CL + z * SL - y), z + w * (z * CL - y * SL - low - z));
      this.turn(D[t], h, lean * w * .9); for (const j of l.toes.slice(1)) { D[j].set(D[t]); this.child(j, t, D[t]); } D[l.paw].set(D[t]); this.child(l.paw, t, D[t]); this.turn(D[l.foot], h, lean * (.72 + .2 * w)); this.child(l.foot, l.paw, D[l.foot]);
      this.solve(l, D[body], D[l.foot], q);
    });
    for (const i of this.others) { const p = this.par[i]; if (p < 0) continue; D[i].set(D[p]); this.child(i, p, D[p]); }
    for (let i = 0; i < this.n; i++) { const e = bones[i].matrixWorld.elements, d = D[i]; for (let c = 0; c < 12; c += 4) { const a = e[c], b = e[c + 1], g = e[c + 2]; e[c] = d[0] * a + d[1] * b + d[2] * g; e[c + 1] = d[3] * a + d[4] * b + d[5] * g; e[c + 2] = d[6] * a + d[7] * b + d[8] * g; } e[12] = Q[3 * i]; e[13] = Q[3 * i + 1]; e[14] = Q[3 * i + 2]; }
  }
  solve(l, Du, Df, q) {                                       // two bones between a given shoulder or hip and a given wrist or hock; the elbow or knee keeps its side
    const { P, Q, D } = this, a = 3 * l.up, b = 3 * l.low, c = 3 * l.foot, r1 = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]], r2 = [P[c] - P[b], P[c + 1] - P[b + 1], P[c + 2] - P[b + 2]], L1 = hypot(...r1), L2 = hypot(...r2), mul = (d, v) => [d[0] * v[0] + d[1] * v[1] + d[2] * v[2], d[3] * v[0] + d[4] * v[1] + d[5] * v[2], d[6] * v[0] + d[7] * v[1] + d[8] * v[2]];
    let u = [Q[c] - Q[a], Q[c + 1] - Q[a + 1], Q[c + 2] - Q[a + 2]], R = hypot(...u); const most = (L1 + L2) * .9992, lim = min(most - 1e-4, max(most - SOFT * (L1 + L2), hypot(P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]))), R1 = R > lim ? lim + (most - lim) * (1 - exp((lim - R) / (most - lim))) : max(R, abs(L1 - L2) * 1.001), give = R - R1; this.miss[q] = give; u = u.map(x => x / R); for (let i = 0; i < 3; i++) Q[a + i] += u[i] * give;      // near its full length a leg stretches softly, and the shoulder blade or hip gives way for the rest
     const t = (L1 * L1 - L2 * L2 + R1 * R1) / (2 * R1), g = sqrt(max(0, L1 * L1 - t * t));
    const e0 = mul(Du, r1), f0 = mul(Df, r2), m = [e0[0] - f0[0], e0[1] - f0[1], e0[2] - f0[2]], s = m[0] * u[0] + m[1] * u[1] + m[2] * u[2]; let v = m.map((x, i) => x - s * u[i]); const vl = hypot(...v) || 1; v = v.map(x => x / vl); const e1 = [0, 1, 2].map(i => u[i] * t + v[i] * g), f1 = [0, 1, 2].map(i => u[i] * R1 - e1[i]);
    Q[b] = Q[a] + e1[0]; Q[b + 1] = Q[a + 1] + e1[1]; Q[b + 2] = Q[a + 2] + e1[2]; this.onto(D[l.up], Du, e0, e1); const Dm = this.t2 ??= new Float64Array(9); for (let i = 0; i < 9; i++) Dm[i] = (D[l.up][i] + Df[i]) / 2; this.square(Dm); this.onto(D[l.low], Dm, mul(Dm, r2), f1);
  }
  square(d) { let a = hypot(d[0], d[3], d[6]); d[0] /= a; d[3] /= a; d[6] /= a; a = d[0] * d[1] + d[3] * d[4] + d[6] * d[7]; d[1] -= a * d[0]; d[4] -= a * d[3]; d[7] -= a * d[6]; a = hypot(d[1], d[4], d[7]); d[1] /= a; d[4] /= a; d[7] /= a; d[2] = d[3] * d[7] - d[6] * d[4]; d[5] = d[6] * d[1] - d[0] * d[7]; d[8] = d[0] * d[4] - d[3] * d[1]; }
  onto(out, base, from, to) {                                 // out: base, then the smallest turn that brings direction `from` onto `to`
    const p = hypot(...from), q = hypot(...to), a = from.map(x => x / p), b = to.map(x => x / q), x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0], c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2], k = 1 / (1 + c), R = [c + x * x * k, x * y * k - z, x * z * k + y, x * y * k + z, c + y * y * k, y * z * k - x, x * z * k - y, y * z * k + x, c + z * z * k], B = [...base]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[3 * i + j] = R[3 * i] * B[j] + R[3 * i + 1] * B[3 + j] + R[3 * i + 2] * B[6 + j]; }
}

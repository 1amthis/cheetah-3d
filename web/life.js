// What goes on all the time, on top of every movement: breathing, blinks, eyes that move before the head, ears that turn one by one, twitches of the tail tip.
// The clips hold none of it, so nothing here repeats. The last class carries the pose over a cut from one clip to the next.
const { min, max, abs, sign, exp, sin, cos, sqrt, log, floor, PI } = Math, RAD = PI / 180, clamp = (x, a, b) => x < a ? a : x > b ? b : x, smooth = (a, b, x) => { x = clamp((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const pulse = (t, up, hold, down) => t < 0 ? 0 : t < up ? smooth(0, up, t) : t < up + hold ? 1 : 1 - smooth(0, down, t - up - hold);

// Breaths a minute. REST: domestic cat at rest, no count for a cheetah was found. PANT: counted on a video of one seated cheetah with its mouth open in the sun (185 to 192)
export const REST = 22, PANT = 188;
// Seconds, all own choices except the blinks (about 4 a minute in domestic cats). `turn`: how far to the side it looks, degrees. `ease`: how briskly the head follows, 1/s (10 = 65 degrees in 0.4 s, as a wild cheetah did on video)
const HOW = { stand: { stay: [1.8, 6], turn: 34, ease: [5, 9] }, scan: { stay: [1.0, 3], turn: 72, ease: [8, 11] }, sit: { stay: [2.5, 8], turn: 42, ease: [4.5, 9] }, lie: { stay: [4, 13], turn: 46, ease: [3.5, 7] }, walk: { stay: [4, 10], turn: 30, ease: [5, 8] }, run: null };

export class Life {
  constructor(THREE, skin, steer, lids) {
    const sk = skin.skeleton, ix = Object.fromEntries(sk.bones.map((b, i) => [b.name, i])), m = new THREE.Matrix4(), q = new THREE.Quaternion(), d = skin.morphTargetDictionary; this.skin = skin; this.steer = steer; this.bones = sk.bones; this.w = skin.morphTargetInfluences;
    const axis = (name, x, y, z) => { q.setFromRotationMatrix(m.extractRotation(sk.boneInverses[ix[name]])); const v = new THREE.Vector3(x, z, -y).normalize().applyQuaternion(q); return { b: sk.bones[ix[name]], v, a: 0, q: new THREE.Quaternion() }; };      // an axis of the animal (forward, left, up), seen from the bone
    const [X, Y, Z] = lids.axis; this.up = lids.turn[0] * RAD; this.down = lids.turn[1] * RAD; this.eye = ['L', 'R'].map(s => [axis('eye' + s, 0, 0, 1), axis('eye' + s, 0, -1, 0)]); this.lid = [[axis('lidUL', X, Y, Z), axis('lidDL', X, Y, Z)], [axis('lidUR', -X, Y, -Z), axis('lidDR', -X, Y, -Z)]]; this.ear = [axis('earL', -.1, .75, .66), axis('earR', .1, .75, -.66)]; this.jaw = axis('jaw', 0, 1, 0);
    this.k = Object.fromEntries(Object.entries({ breath: 'breath_1', nostr: 'nostr_1', twistL: 'twistL_90', twistR: 'twistR_90', pinL: 'pinL_1', pinR: 'pinR_1', jaw: 'jaw_28', left: 'yaw_neckb_32', right: 'yaw_neckb_-32', n1u: 'neck1_40', n1d: 'neck1_-40', nbu: 'neckb_45', nbd: 'neckb_-45', hu: 'head_35', hd: 'head_-35' }).map(([a, b]) => [a, d[b]]));
    this.rand = Math.random; this.quiet = false; this.scan = 0; this.alert = 0; this.reset();
  }
  // a small generator with a start number, so that a film or a log can be made twice
  seed(n) { let s = n % 2147483647 || 1; this.rand = () => (s = s * 16807 % 2147483647) / 2147483647; this.reset(); }
  reset() {
    Object.assign(this, { t: 0, heat: 0, rate: REST, phase: .3, sleepy: .1, gape: 0, G: 0, Gp: 0, eyeY: 0, eyeP: 0, H: 0, Hv: 0, Ht: 0, N: 0, Nv: 0, P: 0, Pv: 0, Pt: 0, ease: 6, side: 1, low: 0, off: 0, offP: 0, nextGaze: 1.5, nextShift: .6, blinkAt: -9, blinkHold: .03, nextBlink: 4 + 8 * this.rand(), tips: [], nextTip: 3 + 4 * this.rand() }); this.ears = [0, 1].map(i => ({ at: -9, kind: 0, hold: 0, size: 1, next: 1.5 + 5 * this.rand() + 2 * i, base: 0, w: 0, p: 0 })); this.log = [];
  }
  between(a, b) { return a + (b - a) * this.rand(); }
  wait(mean, least) { return least - (mean - least) * log(1 - .97 * this.rand()); }                   // events that come at random, but not on top of each other
  blink(hold = .03) { this.blinkAt = this.t; this.blinkHold = hold; this.nextBlink = this.t + this.wait(21, 1.6); }
  // where to look next. The eyes go first and take the head along; small shifts are made by the eyes alone
  glance(how) {
    const far = how.turn, r = this.rand(); this.side = r < .72 ? -this.side : this.side; let y = this.side * far * (.25 + .75 * sqrt(this.rand())); if (this.rand() < .22) y *= .15; const was = this.G; this.G = y * RAD; this.Gp = this.between(-7, 3) * RAD; this.ease = this.between(...how.ease); this.off = 0; if (abs(this.G - was) > 25 * RAD && this.rand() < .25) this.blink(); this.sleepy = min(this.sleepy, .12);
  }
  update(dt, act, speed, run) {                               // act: stand, sit, lie, walk or run; run: strides a second in the gallop
    if (!(dt > 0)) return; this.t += dt; const { t, steer } = this, how = this.scan > t && act !== 'run' ? HOW.scan : HOW[act];
    // ---- warmth from running, breathing
    this.heat = clamp(this.heat + dt * (speed > 6 ? .11 * speed / 11 : speed > 1.8 ? (.22 - this.heat) * .05 : -1 / 120), 0, 1); const h = this.heat; const want = act === 'run' && run ? run * 60 : REST * (PANT / REST) ** min(1, h * 1.35);
    this.rate += (want - this.rate) * (1 - exp(-dt / 1.2)); this.phase = (this.phase + this.rate / 60 * dt * (1 + .06 * sin(t * .31) + .04 * sin(t * .83 + 1))) % 1; const u = this.phase, fast = smooth(70, 150, this.rate), slow = u < .4 ? smooth(0, .4, u) : u < .9 ? 1 - smooth(.4, .9, u) : 0, b = slow * (1 - fast) + (.5 - .5 * cos(2 * PI * u)) * fast, deep = 1 + 1.1 * h * (1 - h) * 2 - .35 * fast;
    this.breath = max(0, deep * (b - .15)); this.nostr = min(1, .35 + .45 * deep) * (u < .4 ? sin(PI * u / .4) : 0) * (1 - .6 * fast); const open = act === 'run' ? 0 : smooth(.24, .62, h); this.gape += (open - this.gape) * (1 - exp(-dt / .5)); this.jawTo = this.gape * (12 + 2.2 * cos(2 * PI * u));
    // ---- gaze
    const own = steer.lookTo === null, ahead = steer.ahead; if (how && !this.quiet) {
      if (t > this.nextGaze) { if (act === 'walk' && abs(this.G) > .02 && this.scan < t) { this.G = 0; this.Gp = -3 * RAD; this.off = 0; } else this.glance(how); this.nextGaze = t + (act === 'walk' && abs(this.G) > .02 ? this.between(.8, 2.2) : this.between(...how.stay)); this.nextShift = t + this.between(.5, 1.6); }
      else if (t > this.nextShift) { this.off = this.between(-8, 8) * RAD; this.offP = this.between(-3, 3) * RAD; this.nextShift = t + this.between(.5, 2.4); }
    } else { this.G *= exp(-dt / .3); this.Gp *= exp(-dt / .3); this.off = this.offP = 0; }
    const moving = smooth(.12, .5, speed), G = own ? ahead * moving + this.G : steer.toLook, Gp = (own ? this.Gp : 0) + (steer.lookUp || 0), e = own && moving < .5 ? this.ease : max(6, this.ease); const lim = own ? 1.35 : 1.25, g = clamp(G, -lim, lim);
    for (let n = Math.ceil(dt / .009), s = dt / n; n--;) {     // the head follows its aim, softened a little at the start; the neck follows the head
      this.Ht += (g - this.Ht) * (1 - exp(-s / .05)); this.Hv += (e * e * (this.Ht - this.H) - 2 * e * this.Hv) * s; this.H += this.Hv * s; const f = min(5, e * .75); this.Nv += (f * f * (this.H - this.N) - 2 * f * this.Nv) * s; this.N += this.Nv * s; this.Pt += (Gp - this.Pt) * (1 - exp(-s / .05)); this.Pv += (36 * (this.Pt - this.P) - 12 * this.Pv) * s; this.P += this.Pv * s;
    }
    const leap = 480 * RAD * dt, ey = clamp(G + this.off - this.H, -22 * RAD, 22 * RAD), ep = clamp(Gp + this.offP - this.P, -12 * RAD, 12 * RAD); this.eyeY += clamp(ey - this.eyeY, -leap, leap); this.eyeP += clamp(ep - this.eyeP, -leap, leap);
    steer.look = this.H; steer.neck = this.N; steer.nod = this.P + this.gape * .9 * RAD * sin(2 * PI * u); this.low += ((steer.headLow || 0) * (1 - smooth(1.4, 2.4, speed)) * smooth(.2, .6, speed) - this.low) * (1 - exp(-dt / .9)); steer.low = this.low;
    // ---- lids. A lying animal lets them sink, until something catches its attention
    if (t > this.nextBlink) this.blink(act === 'lie' && this.rand() < .5 ? .16 : .03); const tired = this.alert || t > this.nextGaze - 1 ? .1 : act === 'lie' ? .46 : act === 'sit' ? .22 : .1; this.sleepy += (tired - this.sleepy) * (1 - exp(-dt / (this.alert ? .3 : 5))); this.shut = max(this.sleepy, pulse(t - this.blinkAt, .075, this.blinkHold, this.blinkHold > .1 ? .28 : .17));
    // ---- ears, each on its own: a quick flick, or a turn to the side that is held
    this.ears.forEach((r, i) => {
      if (t > r.next && act !== 'run' && act !== 'hunt' && !this.alert && !this.quiet) { r.at = t; r.kind = this.rand() < .55 ? 0 : 1; r.hold = this.between(.4, 1.6); r.size = this.between(.75, 1.2); r.next = t + this.wait(9.5, 4) + (r.kind ? r.hold : 0); if (r.kind === 0) this.sleepy = min(this.sleepy, .3); }
      const q = t - r.at, f = r.kind ? 0 : exp(-q / .10) * sin(2 * PI * q * 5.2) * r.size; r.base += ((this.alert ? -5 : act === 'lie' ? 12 : act === 'sit' ? 6 : 2) - r.base) * (1 - exp(-dt / (this.alert ? .15 : 3))); r.w = r.base + (r.kind ? 36 * r.size * pulse(q, .16, r.hold, .28) : 26 * f); r.p = .3 * clamp(f, 0, 1);
    });
    // ---- the tip of the tail
    if (t > this.nextTip && !this.quiet) { if (act !== 'run') this.tips.push([t, this.between(9, act === 'walk' ? 14 : 25) * RAD, this.rand() * 2 * PI]); this.nextTip = t + (this.rand() < .3 ? .7 : this.wait(act === 'walk' ? 12 : 6.5, 1.6)); } if (this.tips.length && t - this.tips[0][0] > 2.6) this.tips.shift();
    for (let j = 0; j < 10; j++) { let a = 0, e = 0; const w = clamp((j - 3) / 6, 0, 1); if (w) for (const [at, A, way] of this.tips) { const q = t - at - .035 * (j - 3); if (q > 0) { const s = A * exp(-q / .32) * sin(2 * PI * q * 1.7); a += s * cos(way); e += s * abs(sin(way)); } } steer.twitch[j] = a * w * (.4 + w); steer.flip[j] = e * w * (.4 + w) * (act === 'lie' || act === 'sit' ? .5 : 1); }
  }
  // ---- writes it all onto the pose of the clip
  apply() {
    const { w, k } = this, turn = (o, a) => { if (a) o.b.quaternion.multiply(o.q.setFromAxisAngle(o.v, a)); }, add = (i, x, most = 1.1) => { if (i !== undefined) w[i] = clamp(w[i] + x, 0, most); };
    const two = (a, b, one, x) => { if (a === undefined || !x) return; const v = one * (w[a] - w[b]) + x; w[a] = clamp(v / one, 0, 1.1); w[b] = clamp(-v / one, 0, 1.1); };      // a bend that has one corrective shape for each direction
    for (const [y, p] of this.eye) { turn(y, this.eyeY); turn(p, this.eyeP); } const q = this.shut - .1; for (const [a, b] of this.lid) { turn(a, this.up * q); turn(b, -this.down * q); }
    this.ears.forEach((r, i) => { const free = 1 - clamp(w[i ? k.pinR : k.pinL], 0, 1); turn(this.ear[i], r.w * RAD * free); add(i ? k.twistR : k.twistL, r.w / 90 * free); add(i ? k.pinR : k.pinL, r.p * free, 1); });
    add(k.breath, this.breath, 1.6); add(k.nostr, this.nostr, 1); if (this.jawTo > .01) { turn(this.jaw, this.jawTo * RAD); add(k.jaw, this.jawTo / 28); }
    const { neck, look, nod, low } = this.steer, D = 1 / RAD; two(k.left, k.right, 32, (.52 * neck + .30 * (look - neck)) * D); two(k.n1u, k.n1d, 40, (.12 * nod) * D - 24 * low); two(k.nbu, k.nbd, 45, .43 * nod * D + 4 * low); two(k.hu, k.hd, 35, .45 * nod * D + 20 * low);
  }
}

// The pose of the clip, kept apart from everything laid over it, and carried softly over a cut. The difference between the old and the new pose is held as an offset that shrinks to nothing.
// A blend of the two clips would also shrink the first moves of the new one, and drag a paw along the ground that should already be lifted.
export class Pose {
  constructor(skin, root) { this.b = skin.skeleton.bones; this.w = skin.morphTargetInfluences; this.n = this.b.length; this.root = this.b.findIndex(b => b.name === root); const f = () => ({ p: new Float32Array(3 * this.n), q: new Float32Array(4 * this.n), w: new Float32Array(this.w.length) }); this.raw = f(); this.old = f(); this.d = f(); this.on = false; this.k = 0; this.t = 0; this.T = 1; this.shift = 0; }
  read(o) { this.b.forEach((b, i) => { b.position.toArray(o.p, 3 * i); b.quaternion.toArray(o.q, 4 * i); }); for (let i = 0; i < this.w.length; i++) o.w[i] = this.w[i]; }
  write(o) { this.b.forEach((b, i) => { b.position.fromArray(o.p, 3 * i); b.quaternion.fromArray(o.q, 4 * i); }); for (let i = 0; i < this.w.length; i++) this.w[i] = o.w[i]; }
  restore() { if (this.on) this.write(this.raw); this.on = false; }
  keep() { this.read(this.raw); this.on = true; }
  lay(k) {                                                    // the offset, k of it
    if (!(k > 0)) return; const { d } = this; this.b.forEach((b, i) => { const p = 3 * i, r = 4 * i, w = 1 - k + k * d.q[r + 3], x = k * d.q[r], y = k * d.q[r + 1], z = k * d.q[r + 2], l = 1 / sqrt(x * x + y * y + z * z + w * w), q = b.quaternion, ax = x * l, ay = y * l, az = z * l, aw = w * l, { x: bx, y: by, z: bz, w: bw } = q; q.set(aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz); b.position.x += k * d.p[p]; b.position.y += k * d.p[p + 1]; b.position.z += k * d.p[p + 2]; }); for (let i = 0; i < this.w.length; i++) this.w[i] += k * d.w[i]; }
  before() { this.read(this.raw); this.lay(this.k); this.read(this.old); this.write(this.raw); this.left = this.k * this.shift; }                      // call with the old clip's pose in place
  after(T, shift = 0) { const o = this.old, n = this.raw, d = this.d; this.read(n); for (let i = 0; i < 3 * this.n; i++) d.p[i] = o.p[i] - n.p[i]; for (let i = 0; i < this.w.length; i++) d.w[i] = o.w[i] - n.w[i];
    for (let i = 0; i < 4 * this.n; i += 4) { const ax = o.q[i], ay = o.q[i + 1], az = o.q[i + 2], aw = o.q[i + 3], bx = -n.q[i], by = -n.q[i + 1], bz = -n.q[i + 2], bw = n.q[i + 3]; let x = aw * bx + ax * bw + ay * bz - az * by, y = aw * by - ax * bz + ay * bw + az * bx, z = aw * bz + ax * by - ay * bx + az * bw, w = aw * bw - ax * bx - ay * by - az * bz; const s = w < 0 ? -1 : 1; d.q[i] = s * x; d.q[i + 1] = s * y; d.q[i + 2] = s * z; d.q[i + 3] = s * w; }
    this.t = 0; this.T = T; this.k = 1; this.shift = shift + this.left; }                                                 // shift: the old clip ended this much further forward. The world takes it over while the offset shrinks
  clear() { this.k = 0; this.shift = 0; }
  step(dt) { if (!this.k) return 0; this.t += dt; const k = this.t >= this.T ? 0 : 1 - smooth(0, this.T, this.t), gone = (this.k - k) * this.shift; this.k = k; return gone; }
}

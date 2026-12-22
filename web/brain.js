// What the animal decides to do next, where it goes, and how it keeps clear of trees, the mound and the edge of the plain.
// Three needs rise and fall: tiredness, restlessness, and attention to something far away that is never shown. They weigh the choice of the next activity.
// Time is compressed: a wild cheetah rests for hours and sprints about once a day. All durations here are own choices, given in seconds.
const { min, max, abs, sign, exp, sin, cos, hypot, atan2, PI } = Math, clamp = (x, a, b) => x < a ? a : x > b ? b : x, turnOf = a => { a = (a + PI) % (2 * PI); return (a < 0 ? a + 2 * PI : a) - PI; };
const LAST = { stand: [4, 12], sit: [20, 45], lie: [40, 90], look: [20, 40], stalk: [20, 40], freeze: [2, 8], sprint: [8, 12], pant: [10, 20], rest: [90, 150] };
const FIRST = 120, APART = 360, STALKS = 120, HANDS = 30;                          // first chase, time between chases, between stalks, and how long a button keeps the animal under command
const GAIT = { walk: 'walk', idle_walk: 'walk', trot_walk: 'walk', stalk_walk: 'walk', walk_idle: 'walk', trot: 'trot', walk_trot: 'trot', gallop: 'gallop', trot_gallop: 'gallop', stalk_gallop: 'gallop', gallop_trot: 'gallop', stalk: 'stalk', walk_stalk: 'stalk' };
const EASY = { walk: 1 / 3, trot: 1 / 9, gallop: 1 / 32, stalk: 1 / 5 }, HARD = { walk: 1, trot: 1 / 6, gallop: 1 / 25, stalk: 1 / 4 }, AHEAD = { walk: 9, trot: 24, gallop: 140, stalk: 7 };      // curves (1/m) it likes, sharpest curves, and how far it checks the way (m)

// ---- the ground it may use: a round plain, less the mound and the groups of trees. Farther out stand flat pictures of trees, which must not come near
export class Land {
  constructor(trees, far, mound) {
    this.x = 5; this.y = -22; this.R = 96; this.mound = mound; this.trees = trees.map(t => [t.x, t.y, t.k === 3 ? 2.4 : 1.8]); this.no = [[mound.x, mound.y, 4.3]];
    const left = trees.slice(); while (left.length) { const g = [left.pop()]; for (let i = 0; i < g.length; i++) for (let j = left.length; j--;) if (hypot(left[j].x - g[i].x, left[j].y - g[i].y) < 22) g.push(...left.splice(j, 1)); const x = (min(...g.map(t => t.x)) + max(...g.map(t => t.x))) / 2, y = (min(...g.map(t => t.y)) + max(...g.map(t => t.y))) / 2; this.no.push([x, y, max(...g.map(t => hypot(t.x - x, t.y - y))) + 8]); }          // trees less than 22 m apart count as one group
    for (let i = 0; i < far.length; i += 4) if (hypot(far[i] - this.x, far[i + 1] - this.y) < this.R + 45) this.no.push([far[i], far[i + 1], 45]);
  }
  free(x, y) { let d = this.R - hypot(x - this.x, y - this.y); for (const [a, b, r] of this.no) d = min(d, hypot(x - a, y - b) - r); return d; }         // metres to the nearest thing it has to keep clear of; below zero: too near
  // the price of a course from (x, y, h): a turn with curvature k into the direction a, then straight on. Nothing if it is clear, more the sooner and the deeper it goes wrong
  price(x, y, h, a, k, L, room) { const n = max(16, Math.ceil(L / 6)), s = L / n; let p = 0, d = turnOf(a - h); for (let i = 1; i <= n; i++) { const t = clamp(d, -k * s, k * s); d -= t; h += t / 2; x += cos(h) * s; y += sin(h) * s; h += t / 2; const f = this.free(x, y); if (f < room) p += (f < 0 ? 1 - f * .25 : (1 - f / room) * .35) * (1.3 - i / n) ** 2 * 16 / n; } return p; }
}

export class Brain {
  constructor(v) { Object.assign(this, v); this.on = false; this.hold = 0; this.rand = Math.random; this.pace = this.paceTo = 1; this.log = []; this.reset(); }      // v: play, clip, steer, life, place, land
  reset() { this.t = 0; this.hand = 0; this.look = 0; this.ask = 0; this.order = this.asked = null; this.was = null; this.line = null; this.danger = 0; this.near = false; this.quick = 0; this.togo = 1e9; this.tired = .25; this.restless = .7; this.lastChase = -1e9; this.lastStalk = -1e9; this.lastMound = -1e9; this.nextEvent = 45; this.doing = 'stand'; this.before = ''; this.rested = false; this.chases = 0; this.gives = 0; this.free(); }
  free() { this.to = null; this.dir = null; this.tight = false; this.steer.lookTo = null; this.steer.headLow = 0; this.steer.want = 0; this.paceTo = 1; this.life.alert = 0; }
  between([a, b]) { return a + (b - a) * this.rand(); }
  say(what, why = '') { this.doing = what; this.log.push([+this.t.toFixed(1), what, why, +this.tired.toFixed(2), +this.restless.toFixed(2)]); if (this.log.length > 4000) this.log.shift(); }
  start() { this.on = true; this.hold = 0; this.reset(); this.run = this.live(this.opening()); }
  command() { this.on = true; this.reset(); this.hold = Infinity; this.run = null; this.say('button', 'start'); this.order = this.asked = this.clip(); }                      // under command from the start
  stop() { this.on = false; this.hand = 0; this.free(); this.pace = 1; }
  // the hand on the wheel: -1 right, 0 straight on, 1 left
  wheel(k) { if (!this.on) return; if (!(this.hold > 0)) { this.free(); this.run = null; this.say('button', 'steering'); this.order = this.asked = null; } this.hold = HANDS; this.hand = k; if (k && !GAIT[this.clip()]) { this.order = this.asked = 'walk'; this.play('walk'); } }
  // ---- a button always wins. Left alone for a while, the animal goes on by itself from what it is doing
  touch(n) { if (!this.on) return this.play(n); this.free(); if (n === 'hunt') { this.hold = 0; this.run = this.live(this.hunt(true)); return; } this.hold = HANDS; this.togo = 1e9; this.run = null; this.say('button', n); this.order = n; this.asked = null; this.obey(1); }
  // under command it gallops only while there is room for it: with trees or the mound ahead it keeps to a trot, and slows down in time
  obey(dt) { if ((this.ask -= dt) > 0 || !this.order) return; this.ask = .25; let n = this.order; if (n === 'gallop' && this.crowded(GAIT[this.clip()] === 'gallop' ? 62 : 110)) n = 'trot'; if (n !== this.asked) { this.asked = n; this.play(n); } }
  crowded(L) { const { steer, land } = this, e = steer.tip; let best = 1e9; for (let i = -12; i <= 12; i++) best = min(best, land.price(e.x, e.y, e.h, e.h + i * PI / 14, HARD.gallop, L, 3)); return best > .02; }
  update(dt) {
    if (!this.on || !(dt > 0)) return; this.t += dt; const g = GAIT[this.clip()], rest = g ? 0 : this.clip() === 'lie_idle' ? 110 : this.clip() === 'sit_idle' ? 220 : 0;
    this.tired = clamp(this.tired + dt * (g === 'gallop' ? .09 : g === 'trot' ? .012 : g ? .0065 : rest ? -1 / rest : 0), 0, 1); this.restless = clamp(this.restless + dt * (g ? -1 / 35 : 1 / 80), 0, 1);
    if (this.hold > 0) { this.obey(dt); if (!this.hand) this.hold -= dt; if (this.hold <= 0) { this.free(); this.say('own will again', this.clip()); this.run = this.live(this.goOn()); } } else this.run.next();
    const to = g === 'gallop' && this.danger > .15 ? min(1, this.paceTo) : this.paceTo; this.pace += clamp(to - this.pace, -dt / (this.quick || 2), dt / (this.quick || 3)); this.guide(g, dt);
  }
  // ---- steering: the way it wants, in wider curves the faster it runs, so that it never leans much more than 30 degrees. If that way comes too near to something, the clear course that turns least away from it
  guide(g, dt) {
    if (!g) { this.line = null; this.course = null; return; } const { steer, land } = this, e = steer.tip, wide = g === 'gallop' ? max(1, this.pace) ** 2 : 1, hard = HARD[g] / wide, easy = this.tight ? hard : EASY[g] / wide, room = g === 'gallop' ? 8 : g === 'trot' ? 4 : this.near ? .3 : 1.5, L = this.to ? min(AHEAD[g], hypot(this.to[0] - e.x, this.to[1] - e.y) + 1) : g === 'gallop' ? clamp(this.togo, 40, 140) : AHEAD[g];
    if (this.hand || this.to || this.dir !== null) this.line = null; else this.line ??= e.h; const aim = this.hand ? e.h + this.hand * 1.3 : this.to ? atan2(this.to[1] - e.y, this.to[0] - e.x) : this.dir ?? this.line;
    if ((this.look -= dt) < 0 || this.course === undefined) {                       // ten times a second is enough
      // what is near counts most
      this.look = .1; const price = (a, k) => land.price(e.x, e.y, e.h, a, k, L, room) + (L > 70 ? 8 * land.price(e.x, e.y, e.h, a, k, 65, room) : 0); this.course = null; this.danger = 0; if (price(aim, easy) > 0) { let best = 1e9; for (let i = -17; i <= 18; i++) { const a = e.h + i * PI / 18, p = price(a, hard), c = p + .12 * abs(turnOf(a - aim)) + .05 * abs(i) * PI / 18 + (this.was === null ? 0 : .10 * abs(turnOf(a - this.was))); if (c < best) { best = c; this.course = a; this.danger = p; } } } this.was = this.course;
    }
    if (this.course !== null) steer.toward(hard, this.course); else if (this.hand) steer.want = this.hand * (easy + hard) / 2; else if (this.to && hypot(this.to[0] - e.x, this.to[1] - e.y) < 4) steer.curve(easy, ...this.to); else steer.toward(easy, aim);
  }
  // ---- small steps the activities are made of
  *wait(s) { const end = this.t + s; while (this.t < end) yield; }
  *take(n) { this.play(n); const want = n === 'sit' ? 'sit_idle' : n === 'lie' ? 'lie_idle' : n; while (this.clip() !== want) yield; }
  // resting in one posture. Now and then something far away draws its attention
  *stay(s) { const end = this.t + s; this.paceTo = this.between([.95, 1.05]); while (this.t < end) { if (this.t > this.nextEvent) { this.nextEvent = this.t + this.between([25, 80]); yield* this.notice(this.between([2.5, 7])); } yield; } this.paceTo = 1; }
  *notice(s, h) { const { steer, life, place } = this; steer.lookTo = h ?? place.heading + (this.rand() < .5 ? -1 : 1) * this.between([.25, 1.15]); life.alert = 1; this.log.push([+this.t.toFixed(1), 'notices something', '', 0, 0]); yield* this.wait(s); if (h === undefined) { steer.lookTo = null; life.alert = 0; } }
  // ---- activities
  *stand(s = this.between(LAST.stand)) { this.say('stand'); yield* this.take('idle'); yield* this.stay(s); }
  *sit(s = this.between(LAST.sit)) { this.say('sit'); this.rested = true; yield* this.take('sit'); yield* this.stay(s); }
  *lie(s = this.between(LAST.lie)) { this.say('lie'); this.rested = true; yield* this.take('lie'); yield* this.stay(s); }
  *walk(p = this.somewhere(), why = '') {
    const { steer, place, life } = this, a = turnOf(atan2(p[1] - place.y, p[0] - place.x) - place.heading), low = this.rand() < 1 / 3 && !this.near, trots = !this.near && this.rand() < .16; this.say('walk', `${hypot(p[0] - place.x, p[1] - place.y).toFixed(0)} m, turn ${(a * 180 / PI).toFixed(0)}°${low ? ', head low' : ''}${trots ? ', trots a little' : ''}${why}`);
    if (!GAIT[this.clip()]) { steer.lookTo = place.heading + clamp(a, -1.2, 1.2); if (this.clip() !== 'idle') yield* this.take('idle'); yield* this.wait(this.between([.5, 1.4])); }          // it looks where it wants to go, then steps off
    this.to = p; this.tight = abs(a) > .9; this.rested = false; this.play('walk'); const from = this.t, late = from + 14 + 1.6 * hypot(p[0] - place.x, p[1] - place.y); let trot = trots ? this.t + this.between([5, 9]) : 1e9, back = 1e9; const left = () => hypot(p[0] - steer.tip.x, p[1] - steer.tip.y), off = () => abs(turnOf(atan2(p[1] - steer.tip.y, p[0] - steer.tip.x) - steer.tip.h));
    while (left() > (this.near ? .7 : 1.4) && !(left() < 4 && off() > 1.4) && this.t < late) { if (this.tight && off() < .35) this.tight = false; if (steer.lookTo !== null && this.clip() === 'walk' && off() < .5) steer.lookTo = null; if (this.t > from + 4) steer.headLow = low ? 1 : 0; if (this.t > trot && left() > 16) { trot = 1e9; back = this.t + this.between([4, 8]); steer.headLow = 0; this.play('trot'); } if (back < 1e9 && (this.t > back || left() < 9)) { back = 1e9; this.play('walk'); } yield; }
    this.to = null; this.dir = null; this.tight = false; steer.headLow = 0; steer.lookTo = null; life.alert = 0;
  }
  *mound() {                                                  // sits at its foot and looks out
    const M = this.land.mound, { place } = this, a = atan2(place.y - M.y, place.x - M.x) + this.between([-.7, .7]); this.lastMound = this.t; if (hypot(place.x - M.x, place.y - M.y) > 9) yield* this.walk([M.x + 8.5 * cos(a), M.y + 8.5 * sin(a)], ', to the mound');
    this.near = true; const b = a + (this.rand() < .5 ? -.6 : .6); yield* this.walk([M.x + 5.2 * cos(b), M.y + 5.2 * sin(b)], ', to its foot'); this.near = false; const s = this.between(LAST.look); this.say('look out at the mound'); this.rested = true; yield* this.take(this.rand() < .75 ? 'sit' : 'idle'); this.life.scan = this.life.t + s; yield* this.stay(s); this.life.scan = 0;
  }
  due() { return max(0, min(1, (this.t - this.lastChase - APART) / 180)); }                    // the longer since the last chase, the more likely the next
  *hunt(sure = false) {
    const { steer, place, life, land } = this; if (this.crowded(80)) yield* this.walk(this.somewhere(), ', to open ground'); const d = this.open(), q = [place.x + 46 * cos(d), place.y + 46 * sin(d)], at = () => atan2(q[1] - place.y, q[0] - place.x); this.lastStalk = this.t; this.say('hunt', sure ? 'button' : ''); yield* this.notice(this.between([2.5, 4.5]), at());
    if (!GAIT[this.clip()] && this.clip() !== 'idle') { yield* this.take('idle'); yield* this.wait(this.between([.8, 2])); }
    if (this.clip() !== 'walk') { this.to = q; this.tight = abs(turnOf(at() - place.heading)) > .9; yield* this.take('walk'); } this.to = q; const w = this.t + this.between([1.5, 4]); while (this.t < w || (abs(turnOf(at() - steer.tip.h)) > .2 && this.t < w + 25)) { this.tight = abs(turnOf(at() - steer.tip.h)) > .5; steer.lookTo = at(); yield; } this.tight = false;          // it faces its target before it crouches
    this.say('stalk'); this.play('stalk'); while (this.clip() !== 'stalk') { steer.lookTo = at(); yield; } const end = this.t + this.between(LAST.stalk); let part = this.t + this.between([3, 7]), still = false; this.quick = .4;
    while (this.t < end || still) { steer.lookTo = at(); if (this.t > part) { still = !still; this.paceTo = still ? 0 : 1; part = this.t + (still ? this.between(LAST.freeze) : this.between([3, 8])); if (still) this.log.push([+this.t.toFixed(1), 'freeze', '', 0, 0]); } yield; } this.quick = 0; this.paceTo = 1;
    if (!sure && this.rand() < .55 - .3 * this.due()) { this.gives++; this.say('gives up'); life.alert = 0; this.to = null; yield* this.wait(1.2); steer.lookTo = null; this.play('walk'); yield* this.wait(this.between([4, 9])); this.rested = false; this.restless *= .5; return; }
    // the sprint: whatever it runs after swerves, and is never caught
    this.to = null; this.dir = at(); this.play('gallop'); while (this.clip() === 'stalk') { steer.lookTo = this.dir; yield; } this.chases++; this.lastChase = this.t; this.say('sprint'); while (this.clip() !== 'gallop') { steer.lookTo = this.dir; yield; } const top = this.between([1.16, 1.27]), stop = this.t + this.between(LAST.sprint); let turn = this.t + this.between([1.5, 3]); this.paceTo = top;
    while (this.t < stop) { this.togo = 13 * (stop - this.t) + 45; if (this.t > turn) { const e = steer.tip, to = [-1, 1].map(s => this.dir + s * this.between([.25, .8])).map(a => [land.price(e.x, e.y, e.h, a, 1 / 45, min(140, this.togo), 10) + .1 * this.rand(), a]).sort((a, b) => a[0] - b[0])[0]; if (to[0] < .1) this.dir = to[1]; turn = this.t + this.between([1.6, 3]); } if (this.course !== null && this.danger > .05) this.dir = this.course; steer.lookTo = steer.tip.h + clamp(turnOf(this.dir - steer.tip.h), -.5, .5); if (stop - this.t < 1.6) this.paceTo = 1; yield; }
    yield* this.recover();
  }
  *recover() {                                                // slows down, stands panting, lies down for a long rest
    this.say('slow down'); this.togo = 45; this.paceTo = 1; this.steer.lookTo = null; this.life.alert = 0; this.to = null; this.dir = null; if (GAIT[this.clip()] === 'gallop') yield* this.take('trot'); yield* this.wait(this.between([1.5, 3])); yield* this.take('walk'); yield* this.wait(this.between([3, 7])); this.say('stand and pant'); yield* this.take('idle'); yield* this.wait(this.between(LAST.pant)); this.tired = 1; yield* this.lie(this.between(LAST.rest)); this.restless = .5;
  }
  // ---- places. A target for a walk lies in free ground, rather ahead than behind, and rather towards the middle of the plain
  somewhere() { const { place, land } = this; let best = -1e9, p = null; for (let i = 0; i < 40; i++) { const a = this.rand() * 2 * PI, r = this.between([15, 40]), x = place.x + r * cos(a), y = place.y + r * sin(a); if (land.free(x, y) < 6) continue; const c = -.5 * abs(turnOf(a - place.heading)) - .012 * hypot(x - land.x, y - land.y) - land.price(place.x, place.y, a, a, 1, r, 2) + .9 * this.rand(); if (c > best) { best = c; p = [x, y]; } } return p || [land.x, land.y]; }
  open() { const { steer, land } = this, e = steer.tip; let best = 1e9, d = 0; for (let i = 0; i < 36; i++) { const a = i / 36 * 2 * PI, c = 2 * land.price(e.x, e.y, e.h, a, 1, 190, 12) + .4 * abs(turnOf(a - e.h)) + .5 * this.rand(); if (c < best) { best = c; d = a; } } return d; }      // a direction with a long clear run
  // ---- what comes next
  *opening() { this.say('stand', 'opening'); yield* this.take('idle'); this.life.scan = this.life.t + 6; yield* this.wait(this.between([5.5, 8])); this.life.scan = 0; yield* this.walk(); }
  *goOn() { const c = this.clip(), g = GAIT[c]; if (g === 'gallop' || this.life.heat > .55) yield* this.recover(); else if (g === 'stalk' || g === 'trot') { yield* this.take('walk'); yield* this.walk(); } else if (g) yield* this.walk(); else if (c === 'lie_idle' || c === 'lie') yield* this.lie(this.between([15, 40])); else if (c === 'sit_idle' || c === 'sit') yield* this.sit(this.between([10, 25])); }
  next() {
    const { t, tired, restless, before, place, land } = this, M = land.mound, W = { lie: .4 + 3.4 * tired * tired, sit: .75 + .3 * tired, stand: .55, walk: .35 + 1.5 * restless, mound: t - this.lastMound > 480 && hypot(place.x - M.x, place.y - M.y) < 70 ? .5 + .4 * restless : 0, hunt: t > FIRST && t - this.lastChase > APART && t - this.lastStalk > STALKS && tired < .6 ? 2 + 4 * this.due() : 0 };
    W[before] = 0; if (this.rested) W.sit = W.lie = 0; if (before === 'stand') { W.walk *= 1.6; if (this.rested) W.stand = 0; }      // after it has sat or lain it goes somewhere else before it rests again
    let r = this.rand() * Object.values(W).reduce((a, b) => a + b, 0); for (const n in W) if (W[n] && (r -= W[n]) <= 0) return n; return 'walk';
  }
  *live(first) { this.free(); this.near = false; this.quick = 0; if (first) { yield* first; this.before = this.doing.startsWith('lie') ? 'lie' : this.doing; } for (;;) { const n = this.next(); yield* this[n](); this.before = n; } }
}

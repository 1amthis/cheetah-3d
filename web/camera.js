// The camera. It goes with the animal: turns slowly after it, keeps the body in the middle, steps back a little for a gallop, and goes round trees and the mound instead of through them.
// Dragging and zooming still work at any time; what the hand sets is kept.
const { min, max, abs, sin, cos, exp, hypot, PI } = Math, turnOf = a => { a = (a + PI) % (2 * PI); return (a < 0 ? a + 2 * PI : a) - PI; }, smooth = (a, b, x) => { x = min(1, max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
export class Camera {
  constructor(v) { Object.assign(this, v); this.mode = 'follow'; this.yaw = this.place.heading; this.yawV = 0; this.dodge = this.dodgeV = this.dodgeTo = 0; this.far = 1; this.look = null; this.tick = 0; this.move = null; this.slip = 0; this.ctl.enablePan = false; this.ctl.addEventListener('start', () => { this.move = null; }); }      // v: ctl, cam, place, steer, land, top. slip: how far the plain has just been moved under the animal after it stood up; the camera stays with the plain
  bone(n) { const e = this.steer.bones[this.steer.ix[n]].matrixWorld.elements; return [e[12], e[13], e[14]]; }
  aim(o) { if (this.mode === 'face') { const [x, y, z] = this.bone('head'), h = this.place.heading + this.steer.look * .6; return [x + .06 * cos(h), y + .06 * sin(h), z - .02]; } const a = this.bone('pelvis'), b = this.bone('thorax'), n = this.bone('head'); return [.45 * a[0] + .45 * b[0] + .10 * n[0], .45 * a[1] + .45 * b[1] + .10 * n[1], .28 * a[2] + .28 * b[2] + .20 * n[2]]; }
  // face: a close view from in front and to the side; follow and free: the whole animal
  set(mode) { const was = this.mode; this.mode = mode; if (mode === 'face') this.move = { r: this.tall ? 2.1 : 1.45, az: this.place.heading + this.side() * .75, el: .10 }; else if (was === 'face') this.move = { r: this.tall ? 9 : 5, az: this.place.heading + this.side() * 1.2, el: .10 }; }
  side() { const p = this.cam.position, h = this.place.heading; return cos(h) * p.y - sin(h) * p.x < 0 ? -1 : 1; }
  // how much stands between the animal and a camera at (x, y, z), or round the camera
  block(x, y, z) { const { place, land } = this; let p = 0; for (const [a, b, r] of land.trees) { const u = a - place.x, v = b - place.y, l = x * x + y * y, t = min(1, max(0, (u * x + v * y) / l)); p += max(0, 1.6 - hypot(u - t * x, v - t * y)) + max(0, r - hypot(u - x, v - y)); } if (hypot(place.x - land.mound.x, place.y - land.mound.y) < 18) for (let i = 1; i <= 12; i++) { const t = i / 12; p += max(0, this.top(place.x + x * t, place.y + y * t) + .25 - (.45 + (z - .45) * t)); } return p; }
  update(dt) {
    if (!(dt > 0)) return; dt = min(dt, .1); const { cam, ctl, place, steer } = this, P = cam.position, T = ctl.target, v = max(0, steer.speed), near = this.mode === 'face';
    // the middle of the picture
    const to = this.aim(), f = 1 - exp(-dt / (near ? .16 : .45)), L = this.look ??= to.slice(); const h = place.heading, dh = turnOf(h - (this.h0 ?? h)); this.h0 = h; const c0 = cos(dh), s0 = sin(dh); [L[0], L[1]] = [c0 * L[0] - s0 * L[1], s0 * L[0] + c0 * L[1]]; L[0] -= this.slip * cos(h); L[1] -= this.slip * sin(h); this.slip = 0; for (let i = 0; i < 3; i++) L[i] += (to[i] - L[i]) * f;
    let ox = P.x - T.x, oy = P.y - T.y, oz = P.z - T.z;
    // turning after the animal, and round things in the way
    let da = 0; if (this.mode !== 'free') { const w = near ? 2.2 : .9, d = turnOf(h - this.yaw); this.yawV += (w * w * d - 2 * w * this.yawV) * dt; da = this.yawV * dt; this.yaw += da; } else { this.yaw = h; this.yawV = 0; }
    if (!this.move && !near) { if ((this.tick -= dt) < 0) { this.tick = .3; const at = a => this.block(cos(a) * ox - sin(a) * oy, sin(a) * ox + cos(a) * oy, P.z); let best = 1e9, k = 0; for (const a of [0, .3, -.3, .6, -.6, .9, -.9, 1.3, -1.3, 1.8, -1.8, 2.5, -2.5]) { const p = at(a) * 4 + abs(a) * .3 + abs(a + this.dodge) * .02; if (p < best) { best = p; k = a; } } this.dodgeTo = k; } const w = 1.1; this.dodgeV += (w * w * this.dodgeTo - 2 * w * this.dodgeV) * dt; const q = this.dodgeV * dt; this.dodgeTo -= q; this.dodge += q; da += q; } else this.dodgeV = 0;
    const c = cos(da), s = sin(da); [ox, oy] = [c * ox - s * oy, s * ox + c * oy];
    // a step back at speed
    const far = near ? 1 : 1 + .22 * smooth(4, 12, v), k = this.far + (far - this.far) * (1 - exp(-dt / 1.1)), z = k / this.far; this.far = k; ox *= z; oy *= z; oz *= z;
    if (this.move) { const m = this.move, r = hypot(ox, oy, oz), g = 1 - exp(-dt / .38), az = Math.atan2(oy, ox), el = Math.asin(oz / r), r1 = r * (m.r * this.far / r) ** g, a1 = az + turnOf(m.az - az) * g, e1 = el + (m.el - el) * g; ox = r1 * cos(e1) * cos(a1); oy = r1 * cos(e1) * sin(a1); oz = r1 * sin(e1); if (abs(r1 / this.far - m.r) < .02 * m.r && abs(turnOf(m.az - a1)) < .02) this.move = null; }
    T.set(...L); P.set(L[0] + ox, L[1] + oy, max(.12, L[2] + oz)); ctl.update();
  }
}

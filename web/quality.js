// Picture quality in steps, and the rule that picks the step by itself. No page or graphics code here, so the rule can be tested alone.
export const STEPS = [                                      // each step costs more than the one before; `dpr` is drawn pixels per screen point
  { dpr: 1, maxDraw: 70000, layers: 2, shadow: 1024, grass: .6 },
  { dpr: 1.25, maxDraw: 110000, layers: 2.5, shadow: 1024, grass: .8 },
  { dpr: 1.5, maxDraw: 150000, layers: 3, shadow: 1024, grass: 1 },
  { dpr: 2, maxDraw: 150000, layers: 3, shadow: 1024, grass: 1 },
  { dpr: 2.5, maxDraw: 150000, layers: 3, shadow: 1024, grass: 1 },
  { dpr: 2.5, maxDraw: 220000, layers: 3.4, shadow: 2048, grass: 1.2 },
  { dpr: 2.5, maxDraw: 300000, layers: 3.8, shadow: 2048, grass: 1.4 } ];
export const NAMED = { low: 0, medium: 2, high: 6 };

// Goes up one step after three good seconds and down within a second when frames come late. A step that was too much is left alone for three
// minutes, then six, then twelve, so the picture never swings between two steps. If a lower step brings no more frames, the quality was not the
// reason (a screen or a power saving mode that allows 30 frames per second, for example): the step is taken back and that rate counts as good.
// Going up builds larger tables, which can cost one long frame. So it waits for `calm`, a moment when the animal stands, sits or lies. Going down never waits.
export class AutoQuality {
  constructor(count, start, apply, calm = () => true, good = () => {}) { Object.assign(this, { count, step: start, apply, calm, good, t: 0, quiet: 3, goal: 1000 / 60, gaps: [], blocked: new Map(), penalty: new Map(), before: 0, changes: 0 }); }
  to(step) { this.step = step; this.quiet = this.t + .7; this.gaps = []; this.changes++; this.apply(step); }
  pause(s) { this.quiet = Math.max(this.quiet, this.t + s); this.gaps = []; }
  frame(ms) {
    if (ms > 250) return this.pause(1); this.t += ms / 1000; if (this.t < this.quiet) return; const g = this.gaps; g.push(ms); let sum = 0, i = g.length; while (i && sum < 800) sum += g[--i]; if (sum < 800) return;
    const last = g.slice(i), m = sum / last.length, late = last.filter(x => x > this.goal * 1.6).length / last.length; if (m < this.goal * .85) this.goal = Math.max(1000 / 60, m);
    if (this.before) { const was = this.before; this.before = 0; if (m > this.goal * 1.15 && m > was * .93) { this.goal = m; this.blocked.delete(this.step + 1); if (this.calm()) return this.to(this.step + 1); } }
    if ((m > this.goal * 1.15 || late > .15) && this.step > 0) { const p = this.penalty.get(this.step) || 180; this.blocked.set(this.step, this.t + p); this.penalty.set(this.step, Math.min(p * 2, 1440)); this.before = m; return this.to(this.step - 1); }
    let all = 0; for (const x of g) all += x; while (all > 3600) all -= g.shift(); if (all < 3000) return;
    if (all / g.length > this.goal * 1.06 || g.filter(x => x > this.goal * 1.35).length > g.length * .04) return; this.good(this.step);
    if (this.step < this.count - 1 && this.t >= (this.blocked.get(this.step + 1) || 0) && this.calm()) this.to(this.step + 1);
  }
}

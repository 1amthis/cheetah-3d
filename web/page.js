// The page round the animal: clip buttons, quality, and the measurements of a real device.
const LABEL = { idle: 'Stand', look: 'Look around', walk: 'Walk', trot: 'Trot', gallop: 'Gallop', stalk: 'Stalk', sit: 'Sit down', lie: 'Lie down' };
const $ = id => document.getElementById(id), button = (parent, text, f) => { const b = document.createElement('button'); b.textContent = text; b.onclick = f; parent.append(b); return b; };
const mean = a => a.reduce((s, x) => s + x, 0) / (a.length || 1), top = (a, k) => a.slice().sort((x, y) => y - x).slice(0, Math.max(1, Math.round(a.length * k)));

import { STEPS, NAMED, AutoQuality } from './quality.js';

export function page(v) {
  const { params, acts, js, again, renderer, ctl, persp } = v;
  const high = (+params.get('sun') || 23) * Math.PI / 180, az = 12 * Math.PI / 180;                        // late afternoon: the sun stands 23 degrees high, a little to the side of where the animal starts to walk
  v.setLight({ keydir: [Math.cos(az) * Math.cos(high), Math.sin(az) * Math.cos(high), Math.sin(high)], key: 4.8, keycol: [1, .74, .43], sky: .42, skycol: [.66, .68, .78], ground: [.92, .56, .27], fill: 0 });      // strong warm sun, weak sky, warm light thrown up by the plain
  const land = v.openSetting(); Object.assign(v.place, land.begin()); ctl.maxPolarAngle = 1.55; ctl.target.set(-.05, 0, .48); if (innerWidth < innerHeight) persp.position.set(3.0, 8.6, 1.25); else persp.position.set(1.75, 4.75, .86);      // upright screens need more distance to hold the whole animal
  ctl.update();

  // ---- clips
  const row = $('clips'), marks = {};
  for (const n in LABEL) if (acts[n] || n === 'look') marks[n] = button(row, LABEL[n], () => v.brain().touch(n));
  v.onClip(n => { clip = n; const shown = { sit_idle: 'sit', lie_idle: 'lie', up_sit: null, up_lie: null }; const k = n in shown ? shown[n] : n; for (const m in marks) { marks[m].setAttribute('aria-pressed', m === k); if (m === k) marks[m].scrollIntoView({ block: 'nearest', inline: 'nearest' }); } });
  const slow = button($('tools'), 'Slow motion', () => { const on = slow.getAttribute('aria-pressed') !== 'true'; slow.setAttribute('aria-pressed', on); v.setRate(on ? .25 : 1); });
  // ---- quality: by itself, or one of three fixed steps
  let auto = null, fixed = null, fit = () => {}; const kinds = { auto: 'Auto', high: 'High', medium: 'Medium', low: 'Low' }, use = (step, now) => { v.setQuality(step, now); fit(); };
  const STILL = ['idle', 'sit_idle', 'lie_idle'], calm = () => measuring || STILL.includes(clip);
  // The last step that ran well is kept on the device, and the next visit starts one step below it. Without storage every visit starts from Medium
  let kept = -1, measuring = false, clip = null; try { const s = localStorage.getItem('cheetah-step'); if (/^\d$/.test(s) && +s < STEPS.length) kept = +s; } catch {}
  const keep = k => { if (k === kept) return; kept = k; try { localStorage.setItem('cheetah-step', k); } catch {} };
  function choose(n) { const first = kept < 0 ? NAMED.medium : Math.max(0, kept - 1); auto = n === 'auto' ? new AutoQuality(STEPS.length, first, k => use(STEPS[k]), calm, keep) : null; fixed = n === 'auto' ? 'medium' : n; use(STEPS[auto ? first : NAMED[fixed]]); for (const b of $('quality').children) b.setAttribute('aria-pressed', b.textContent === kinds[n]); try { sessionStorage.setItem('cheetah-quality', n); } catch {} }
  for (const n in kinds) button($('quality'), kinds[n], () => choose(n));
  const quality = () => auto ? `automatic quality, step ${auto.step + 1} of ${STEPS.length}` : `${fixed} quality`;

  const steps = [['None', 0], ['Little', .5], ['Normal', 1], ['Much', 1.6]];
  for (const [name, n] of steps) { const b = button($('grass'), name, () => { v.setGrass(n); for (const o of $('grass').children) o.setAttribute('aria-pressed', o === b); }); b.setAttribute('aria-pressed', n === 1); }

  // ---- the parts of the panel, one open at a time. Left alone, the panel fades away and leaves the picture; any touch, move or key brings it back
  const doors = [...document.querySelectorAll('[data-opens]')], show = d => { for (const o of doors) { const on = o === d && $(o.dataset.opens).hidden; $(o.dataset.opens).hidden = !on; o.setAttribute('aria-expanded', on); } }; for (const d of doors) { d.setAttribute('aria-expanded', false); d.setAttribute('aria-controls', d.dataset.opens); d.onclick = () => show(d); }
  let lift = null; const centre = dt => { const to = (($('panel').classList.contains('away') ? 0 : $('panel').offsetHeight) - live.offsetHeight) / 2; if (lift === to) return; lift = lift === null || Math.abs(to - lift) < .5 ? to : lift + (to - lift) * (1 - Math.exp(-dt / .35)); persp.setViewOffset(innerWidth, innerHeight, 0, lift, innerWidth, innerHeight); };      // the animal stays in the middle of the free part of the window
  // The touch that brings it back does nothing else: the browser looks for the target of a tap only when the finger is lifted, so the panel takes no touch until that tap is over
  let seen = performance.now(), hush = 0; const face = $('panel').classList, wake = e => { seen = performance.now(); if (face.contains('away')) { face.remove('away'); if (e.type === 'pointerdown') face.add('waking'); } }; for (const e of ['pointerdown', 'pointermove', 'keydown', 'focusin', 'wheel', 'click']) addEventListener(e, wake, { passive: true, capture: true });
  for (const e of ['pointerup', 'pointercancel']) addEventListener(e, () => { if (face.contains('waking')) { clearTimeout(hush); hush = setTimeout(() => face.remove('waking'), 400); } }, { passive: true });
  const fade = t => { if (t - seen > 8000 && doors.every(d => $(d.dataset.opens).hidden) && !$('panel').querySelector(':focus-visible')) $('panel').classList.add('away'); };
  // ---- driving
  $('hunt').onclick = () => { v.brain().touch('hunt'); $('hunt').blur(); }; const wheel = k => v.brain().wheel(k); for (const [id, k] of [['left', 1], ['right', -1]]) { const b = $(id), off = () => { if (b.getAttribute('aria-pressed') === 'true') { b.setAttribute('aria-pressed', false); wheel(0); } }; b.onpointerdown = e => { b.setPointerCapture(e.pointerId); b.setAttribute('aria-pressed', true); wheel(k); }; b.onpointerup = b.onpointercancel = b.onlostpointercapture = off; b.oncontextmenu = e => e.preventDefault(); b.onkeydown = e => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { b.setAttribute('aria-pressed', true); wheel(k); } }; b.onkeyup = b.onblur = off; }
  const KEY = { ArrowLeft: 1, ArrowRight: -1 }; addEventListener('keydown', e => { if (KEY[e.key] && !e.repeat) { e.preventDefault(); wheel(KEY[e.key]); } }); addEventListener('keyup', e => { if (KEY[e.key]) wheel(0); });
  const SAYS = { stand: 'Standing', sit: 'Sitting', lie: 'Lying down', walk: 'Walking', hunt: 'Has seen something', stalk: 'Stalking', sprint: 'Sprinting', 'gives up': 'Gave up', 'slow down': 'Slowing down', 'stand and pant': 'Catching its breath', 'look out at the mound': 'Looking out', button: 'Under your command', 'own will again': 'Walking' }; let said = ''; const tell = () => { const b = v.brain(), s = b.on ? b.doing === 'lie' && b.life.heat > .3 ? 'Resting after the sprint' : SAYS[b.doing] || '' : ''; if (s !== said) $('doing').textContent = said = s; };
  // ---- camera
  const eye = v.camera(); eye.tall = innerWidth < innerHeight; for (const [id, name] of [['follow', 'Follow'], ['free', 'Stay in place'], ['face', 'Face']]) { const b = button($('camera'), name, () => { eye.tall = innerWidth < innerHeight; eye.set(id); for (const o of $('camera').children) o.setAttribute('aria-pressed', o === b); }); b.setAttribute('aria-pressed', id === 'follow'); }

  // ---- readout: time between frames, and apart from it the JavaScript time inside a frame
  const N = 180, gaps = [], parts = { animation: [], passes: [], detail: [], draw: [] }; let last = 0, shown = 0, watch = null, testing = false;
  const summary = (g, p) => { const total = Object.values(p).reduce((s, a) => s + mean(a), 0); return { fps: 1000 / mean(g), slow: 1000 / mean(top(g, .05)), js: total, animation: mean(p.animation), passes: mean(p.passes), detail: mean(p.detail), draw: mean(p.draw) }; };
  const text = s => `${s.fps.toFixed(0)} frames per second, ${s.slow.toFixed(0)} in the slowest moments. JavaScript ${s.js.toFixed(1)} ms per frame: animation ${s.animation.toFixed(1)}, fur passes ${s.passes.toFixed(1)}, hair selection ${s.detail.toFixed(1)}, drawing calls ${s.draw.toFixed(1)}`;
  const live = $('live'); live.hidden = !params.has('fps'); $('show').onclick = () => { live.hidden = !live.hidden; $('show').setAttribute('aria-pressed', !live.hidden); };
  $('show').setAttribute('aria-pressed', !live.hidden); addEventListener('keydown', e => { if (e.key === 'f') $('show').click(); });

  function loop(t) {
    requestAnimationFrame(loop); if (!v.live()) return;
    const gap = last ? t - last : 16; if (!last) seen = t; last = t; if (auto && !testing) auto.frame(gap); const a = performance.now(); v.advance(Math.min(.1, gap / 1000)); js.animation = performance.now() - a; v.passes(); eye.update(Math.min(.1, gap / 1000)); v.picture(); v.clear(); tell(); fade(t); centre(gap / 1000);
    if (gap < 1000) { gaps.push(gap); for (const k in parts) parts[k].push(js[k]); if (watch) { watch.g.push(gap); for (const k in parts) watch.p[k].push(js[k]); } }
    if (gaps.length > N) { gaps.shift(); for (const k in parts) parts[k].shift(); }
    if (!live.hidden && t - shown > 400) { shown = t; live.textContent = `${text(summary(gaps, parts))}. ${v.stats().hairs.toLocaleString('en')} hairs, ${renderer.domElement.width} × ${renderer.domElement.height} pixels, ${quality()}.`; }
  }

  // ---- the tests. The short one starts from Medium. For single parts it runs that part four extra times: a quarter of the time it adds is what the part
  // costs on this device. A screen that is already at its limit hides small costs
  const wait = ms => new Promise(r => setTimeout(r, ms)), MORE = 4, five = k => [() => { again[k] = MORE; }, () => { again[k] = 0; }, 'part'], M = STEPS[NAMED.medium], H = STEPS[NAMED.high], set = s => [() => use({ ...M, ...s }, true), () => use(M, true)], none = [() => {}, () => {}];
  const TEST = [['Everything', ...none], ['Pixel ratio 2', ...set({ dpr: 2 })], ['Pixel ratio 2.5', ...set({ dpr: 2.5 })], ['Hairs and shadow of High', ...set({ maxDraw: H.maxDraw, layers: H.layers, shadow: H.shadow })], ['All of it, as High', ...set(H)], ['Shadow', ...five('shadow')], ['Hair table', ...five('table')], ['Drawing the hair', ...five('hair')], ['Grass', ...five('grass')], ['Everything again', ...none]];
  const record = async ms => { watch = { g: [], p: { animation: [], passes: [], detail: [], draw: [] } }; await wait(ms); const w = watch; watch = null; const g = w.g; return { ms: mean(g), mid: g.slice().sort((x, y) => x - y)[g.length >> 1], s: g.length > 5 ? summary(g, w.p) : null }; };
  const device = () => { const gl = renderer.getContext(), ex = gl.getExtension('WEBGL_debug_renderer_info'), clip = [...row.children].find(b => b.getAttribute('aria-pressed') === 'true'); return `${clip ? clip.textContent.toLowerCase() : 'moving'}, ${innerWidth} × ${innerHeight}, screen ratio ${devicePixelRatio}. Graphics: ${gl.getParameter(ex ? ex.UNMASKED_RENDERER_WEBGL : gl.RENDERER)}`; };
  const res = $('result'), rate = s => `${s.fps.toFixed(1)} frames per second, ${s.slow.toFixed(0)} in the slowest moments`;
  async function run(f) { const all = [$('measure'), $('minute')]; for (const b of all) b.disabled = true; $('copy').hidden = true; testing = true; try { res.textContent = await f(); } finally { testing = false; for (const b of all) b.disabled = false; $('copy').hidden = false; if (auto) auto.pause(1); } }
  $('measure').onclick = () => run(async () => {
    const got = [], back = auto ? STEPS[auto.step] : STEPS[NAMED[fixed]]; use(M, true);
    for (const [name, on, undo, part] of TEST) { res.textContent = `Measuring: ${name.toLowerCase()} (${got.length + 1} of ${TEST.length}). Keep this page in view.`; on(); await wait(400); got.push({ name, part, px: renderer.domElement.width, hairs: v.stats().hairs, ...await record(1900) }); undo(); }
    use(back, true); const base = (got[0].ms + got[got.length - 1].ms) / 2;
    return got.map(g => !g.s ? `${g.name}: not enough frames` : g.part ? `${g.name}: ${((g.ms - base) / MORE).toFixed(1)} ms each (${g.ms.toFixed(1)} ms with ${MORE} extra)` : g === got[0] ? `${g.name}: ${text(g.s)}` : `${g.name}: ${rate(g.s)}, middle gap ${g.mid.toFixed(1)} ms, ${g.px} pixels wide, ${g.hairs.toLocaleString('en')} hairs`).join('. ') + `. Medium quality, ${device()}`;
  });
  $('minute').onclick = () => run(async () => {                // one minute as it is used, automatic steps included: a phone slows down when it gets warm
    testing = false; measuring = true; const got = []; for (let i = 0; i < 6; i++) { res.textContent = `Measuring one minute: ${i * 10} seconds done. Keep this page in view.`; const r = await record(10000); got.push(`${i * 10} to ${i * 10 + 10} s: ${r.s ? rate(r.s) : 'not enough frames'}, ${auto ? `step ${auto.step + 1}` : fixed}, ${renderer.domElement.width} pixels wide`); }
    measuring = false; return `${got.join('. ')}. ${quality()[0].toUpperCase() + quality().slice(1)}, ${device()}`;
  });
  $('copy').onclick = () => navigator.clipboard.writeText($('result').textContent).then(() => { $('copy').textContent = 'Copied'; }, () => { $('copy').textContent = 'Select the text to copy it'; });

  $('load').hidden = true; $('panel').hidden = false;
  fit = () => { v.fit(); persp.setViewOffset(innerWidth, innerHeight, 0, lift, innerWidth, innerHeight); }; addEventListener('resize', fit); centre(0); fit();
  choose(v.wish !== 'auto' ? v.wish : (() => { try { const s = sessionStorage.getItem('cheetah-quality'); return kinds[s] ? s : 'auto'; } catch { return 'auto'; } })());
  if (acts[params.get('clip')]) { v.play(params.get('clip')); v.brain().command(); } else { v.play('idle'); v.brain().start(); } requestAnimationFrame(loop);
}

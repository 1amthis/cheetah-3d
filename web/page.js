// The page round the animal: clip buttons, quality, and the measurements of a real device.
const LABEL = { idle: 'Stand', look: 'Look around', walk: 'Walk', trot: 'Trot', gallop: 'Gallop', stalk: 'Stalk', sit: 'Sit down' };
const $ = id => document.getElementById(id), button = (parent, text, f) => { const b = document.createElement('button'); b.textContent = text; b.onclick = f; parent.append(b); return b; };
const mean = a => a.reduce((s, x) => s + x, 0) / (a.length || 1), top = (a, k) => a.slice().sort((x, y) => y - x).slice(0, Math.max(1, Math.round(a.length * k)));

export function page(v) {
  const { params, quality, q, acts, js, off, renderer, fur, ctl, persp } = v;
  v.setLight({ keydir: [.35, .5, .8], key: 3.2, keycol: [1, .9, .74], sky: .75, skycol: [.62, .72, .9], ground: [.34, .28, .16], fill: 0 });
  v.ground.visible = true; ctl.maxPolarAngle = 1.53;
  if (innerWidth < innerHeight) persp.position.set(3.1, 6.6, 2.0);           // upright screens need more distance to hold the whole animal
  ctl.update();

  // ---- clips
  const row = $('clips'), marks = {};
  for (const n in LABEL) if (acts[n]) marks[n] = button(row, LABEL[n], () => v.play(n));
  v.onClip(n => { const shown = { sit_idle: 'sit', up_sit: null }; const k = n in shown ? shown[n] : n; for (const m in marks) { marks[m].setAttribute('aria-pressed', m === k); if (m === k) marks[m].scrollIntoView({ block: 'nearest', inline: 'nearest' }); } });
  const slow = button($('tools'), 'Slow motion', () => { const on = slow.getAttribute('aria-pressed') !== 'true'; slow.setAttribute('aria-pressed', on); v.setRate(on ? .25 : 1); });
  for (const n of ['high', 'medium', 'low']) { const b = button($('quality'), n[0].toUpperCase() + n.slice(1), () => { if (n === quality) return; try { sessionStorage.setItem('cheetah-quality', n); if (params.has('q')) { params.delete('q'); history.replaceState(null, '', `${location.pathname}?${params}`); } } catch {} b.textContent = 'Reloading'; location.reload(); }); b.setAttribute('aria-pressed', n === quality); }

  // ---- readout: time between frames, and apart from it the JavaScript time inside a frame
  const N = 180, gaps = [], parts = { animation: [], passes: [], detail: [], draw: [] }; let last = 0, shown = 0, watch = null;
  const summary = (g, p) => { const total = Object.values(p).reduce((s, a) => s + mean(a), 0); return { fps: 1000 / mean(g), slow: 1000 / mean(top(g, .05)), js: total, animation: mean(p.animation), passes: mean(p.passes), detail: mean(p.detail), draw: mean(p.draw) }; };
  const text = s => `${s.fps.toFixed(0)} frames per second, ${s.slow.toFixed(0)} in the slowest moments. JavaScript ${s.js.toFixed(1)} ms per frame: animation ${s.animation.toFixed(1)}, fur passes ${s.passes.toFixed(1)}, hair selection ${s.detail.toFixed(1)}, drawing calls ${s.draw.toFixed(1)}`;
  const live = $('live'); live.hidden = !params.has('fps'); $('show').onclick = () => { live.hidden = !live.hidden; $('show').setAttribute('aria-pressed', !live.hidden); };
  $('show').setAttribute('aria-pressed', !live.hidden); addEventListener('keydown', e => { if (e.key === 'f') $('show').click(); });

  function loop(t) {
    requestAnimationFrame(loop); if (!v.live()) return;
    const gap = last ? t - last : 16; last = t; const a = performance.now(); v.advance(Math.min(.1, gap / 1000)); ctl.update(); js.animation = performance.now() - a; v.draw(); v.clear();
    if (gap < 1000) { gaps.push(gap); for (const k in parts) parts[k].push(js[k]); if (watch) { watch.g.push(gap); for (const k in parts) watch.p[k].push(js[k]); } }
    if (gaps.length > N) { gaps.shift(); for (const k in parts) parts[k].shift(); }
    if (!live.hidden && t - shown > 400) { shown = t; live.textContent = `${text(summary(gaps, parts))}. ${v.stats().hairs.toLocaleString('en')} hairs, ${renderer.domElement.width} × ${renderer.domElement.height} pixels.`; }
  }

  // ---- the test: everything, then the same without one part at a time, so the cost of each part shows on this device
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const TEST = [['Everything', () => {}, () => {}], ['Without the surface-normal pass', () => { off.normals = true; }, () => { off.normals = false; }], ['Without the shadow pass', () => { off.shadow = true; }, () => { off.shadow = false; }], ['Without hair', () => { fur.mesh.visible = false; }, () => { fur.mesh.visible = true; }]];
  $('measure').onclick = async () => {
    const out = [], res = $('result'), go = $('measure'); go.disabled = true; $('copy').hidden = true;
    for (const [name, on, undo] of TEST) { res.textContent = `Measuring: ${name.toLowerCase()} (${out.length + 1} of ${TEST.length}). Keep this page in view.`; on(); await wait(500); watch = { g: [], p: { animation: [], passes: [], detail: [], draw: [] } }; await wait(3500); const w = watch; watch = null; undo(); out.push(w.g.length > 5 ? `${name}: ${out.length ? `${(1000 / mean(w.g)).toFixed(1)} frames per second, ${mean(w.g).toFixed(1)} ms` : text(summary(w.g, w.p))}` : `${name}: not enough frames`); }
    const gl = renderer.getContext(), ex = gl.getExtension('WEBGL_debug_renderer_info'), clip = [...row.children].find(b => b.getAttribute('aria-pressed') === 'true');
    res.textContent = `${out.join('. ')}. ${quality[0].toUpperCase() + quality.slice(1)} quality, ${clip ? clip.textContent.toLowerCase() : 'moving'}, ${innerWidth} × ${innerHeight} at ${renderer.getPixelRatio()}, ${v.stats().hairs.toLocaleString('en')} hairs. Graphics: ${gl.getParameter(ex ? ex.UNMASKED_RENDERER_WEBGL : gl.RENDERER)}`; go.disabled = false; $('copy').hidden = false;
  };
  $('copy').onclick = () => navigator.clipboard.writeText($('result').textContent).then(() => { $('copy').textContent = 'Copied'; }, () => { $('copy').textContent = 'Select the text to copy it'; });

  $('load').hidden = true; $('panel').hidden = false;
  const fit = () => { v.fit(); persp.setViewOffset(innerWidth, innerHeight, 0, ($('panel').offsetHeight - live.offsetHeight) / 2, innerWidth, innerHeight); }; addEventListener('resize', fit); fit(); new ResizeObserver(fit).observe($('panel')); new ResizeObserver(fit).observe(live);       // centre the animal in the free part of the window
  v.play(acts[params.get('clip')] ? params.get('clip') : 'walk'); requestAnimationFrame(loop);
}

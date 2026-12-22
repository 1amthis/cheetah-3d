// Real-time fur. The body is posed once per frame into textures (one texel per vertex). The skin, its shadow, the thin hair ribbons
// and the optional shells all read those textures, so skinning and the corrective shapes run once however much is drawn.
import * as THREE from 'three';
import { U, LIGHT, VIEW } from './light.js';
const W = 256, SW = 1024, G = 64;                           // widths of the vertex textures and of the strand textures; hairs per drawn group
const texel = k => ((k >> 11) * 2 + (k & 1)) * SW + ((k & 2047) >> 1);      // where strand k lives: two rows filled side by side, because chips shade in blocks of 2 by 2
const fsq = /* glsl */`void main(){ vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.); gl_Position=vec4(p,0.,1.); }`;
const smooth = x => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
function rng(s) { return () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
class Noise3 {                                              // smooth value noise, three channels
  constructor(seed) { const r = rng(seed); this.g = new Float32Array(32768 * 3); for (let i = 0; i < this.g.length; i++) this.g[i] = (r() + r() + r() - 1.5) * 1.9; }
  at(x, y, z, o) { const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z); let a = x - X, b = y - Y, c = z - Z; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); c = c * c * (3 - 2 * c); o[0] = o[1] = o[2] = 0;
    for (let i = 0; i < 8; i++) { const u = i & 1, v = i >> 1 & 1, w = i >> 2, k = (((X + u) & 31) + ((Y + v) & 31) * 32 + ((Z + w) & 31) * 1024) * 3, m = (u ? a : 1 - a) * (v ? b : 1 - b) * (w ? c : 1 - c); o[0] += this.g[k] * m; o[1] += this.g[k + 1] * m; o[2] += this.g[k + 2] * m; } return o; }
}
const hash = (x, y, z, k) => { let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 2147483647) ^ Math.imul(k, 1274126177); h = Math.imul(h ^ h >>> 13, 1274126177); return ((h ^ h >>> 16) >>> 0) / 4294967296; };
function cellPoint(p, s, o) {                               // nearest jittered cell point: hairs in a cell lean together
  const x = Math.floor(p[0] / s), y = Math.floor(p[1] / s), z = Math.floor(p[2] / s); let best = 1e9;
  for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) for (let k = -1; k < 2; k++) { const X = x + i, Y = y + j, Z = z + k, a = (X + hash(X, Y, Z, 1)) * s, b = (Y + hash(X, Y, Z, 2)) * s, c = (Z + hash(X, Y, Z, 3)) * s, d = (a - p[0]) ** 2 + (b - p[1]) ** 2 + (c - p[2]) ** 2; if (d < best) { best = d; o[0] = a; o[1] = b; o[2] = c; } }
  return Math.sqrt(best);
}
const target = (w, h, types) => { const r = new THREE.WebGLRenderTarget(w, h, { count: types.length, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false, format: THREE.RGBAFormat, type: THREE.FloatType }); types.forEach((t, i) => { r.textures[i].type = t; r.textures[i].minFilter = r.textures[i].magFilter = THREE.NearestFilter; }); return r; };
export class Fur {
  constructor(renderer, skin, coat, mask, opt) {
    Object.assign(this, { renderer, skin, coat, opt: { strands: 400000, maxDraw: 220000, seg: 5, shells: 0, layers: 3.4, ...opt } });
    const g = skin.geometry, n = this.nv = g.attributes.position.count; this.rowsV = Math.ceil(n / W);
    this.V = target(W, this.rowsV, [THREE.FloatType, THREE.HalfFloatType, THREE.HalfFloatType]); this.again = { table: 0 };
    // ---- pass 1: skinning and correctives, drawn as one point per vertex
    this.matV = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, blending: THREE.NoBlending, vertexShader: /* glsl */`
      in vec3 _off,_comb; in vec3 _fur; in vec3 _grm; in vec3 aList; uniform highp usampler2D uList; uniform float uW[COUNT]; out vec4 a,b,c; uniform mat4 uRoot; uniform float uRows;
      #include <common>
      #include <skinning_pars_vertex>
      vec3 corr(uvec2 e){ return vec3(ivec3(int(e.x<<16u)>>16,int(e.x)>>16,int(e.y<<16u)>>16))*uW[int(e.y>>16u)]; }
      void main(){
        #include <beginnormal_vertex>
        #include <skinbase_vertex>
        #include <begin_vertex>
        vec3 cs=vec3(0.); int first=int(aList.x),last=first+int(aList.y); for(int i=first;i<last;i++){ uvec4 e=texelFetch(uList,ivec2(i&511,i>>9),0); cs+=corr(e.xy)+corr(e.zw); }      // only the corrective shapes that move this vertex, two per texel
        transformed+=cs*RANGE+_off;
        #include <skinning_vertex>
        mat4 sm=bindMatrixInverse*(skinWeight.x*boneMatX+skinWeight.y*boneMatY+skinWeight.z*boneMatZ+skinWeight.w*boneMatW)*bindMatrix;
        mat3 r=mat3(uRoot)*mat3(sm); a=vec4((uRoot*vec4(transformed,1.)).xyz,_fur.y); b=vec4(normalize(r*objectNormal),aList.z); c=vec4(normalize(r*_comb),_grm.z);
        int i=gl_VertexID; gl_Position=vec4((float(i%${W})+.5)/${W}.*2.-1.,(float(i/${W})+.5)/uRows*2.-1.,0.,1.); gl_PointSize=1.;
      }`, fragmentShader: /* glsl */`precision highp float; in vec4 a,b,c; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; layout(location=2) out vec4 o2; void main(){ o0=a; o1=b; o2=c; }`, uniforms: { uRoot: { value: new THREE.Matrix4() }, uRows: { value: this.rowsV }, uList: { value: null }, uW: { value: null } } });
    const pg = new THREE.BufferGeometry(); for (const k of ['position', 'normal', 'skinIndex', 'skinWeight', '_off', '_comb', '_fur', '_grm']) pg.setAttribute(k, g.attributes[k]); this.correctives(g, pg); pg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);
    const pts = this.points = new THREE.Points(pg, this.matV); pts.isSkinnedMesh = true; pts.skeleton = skin.skeleton; pts.bindMatrix = skin.bindMatrix; pts.bindMatrixInverse = skin.bindMatrixInverse; pts.bindMode = 'attached'; pts.frustumCulled = false; pts.matrixAutoUpdate = false;
    this.sceneV = new THREE.Scene(); this.sceneV.add(pts); this.sceneV.matrixWorldAutoUpdate = false; this.camV = new THREE.Camera();
    this.normals(); this.build(mask); this.shaders();
  }
  // The corrective shapes are local: a vertex is moved by 4 of the 72 on average. Each vertex gets a short list of (shape, offset),
  // 16 bits per number and two entries per texel, in place of a loop over all shapes and a 26 MB texture.
  correctives(g, pg) {
    const M = g.morphAttributes.position || [], n = this.nv, big = Math.max(1e-9, ...M.map(m => m.array.reduce((s, v) => Math.max(s, Math.abs(v)), 0))), out = [], list = new Float32Array(n * 3), q = v => Math.round(v / big * 32767) & 65535, shapes = M.length;
    for (let i = 0; i < n; i++) { const o = []; M.forEach((m, k) => { const x = m.getX(i), y = m.getY(i), z = m.getZ(i); if (Math.abs(x) + Math.abs(y) + Math.abs(z) > 1e-6) o.push(q(x) | q(y) << 16, q(z) | k << 16); }); if (o.length % 4) o.push(0, shapes << 16); list[3 * i] = out.length / 4; list[3 * i + 1] = o.length / 4; for (const v of o) out.push(v); }
    const rows = Math.max(1, Math.ceil(out.length / 4 / 512)), d = new Uint32Array(512 * rows * 4); d.set(out.map(v => v >>> 0)); const t = new THREE.DataTexture(d, 512, rows, THREE.RGBAIntegerFormat, THREE.UnsignedIntType); t.internalFormat = 'RGBA32UI'; t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true;
    pg.setAttribute('aList', new THREE.BufferAttribute(list, 3)); this.weights = new Float32Array(shapes + 1); this.matV.defines = { COUNT: shapes + 1, RANGE: (big / 32767).toExponential(8) }; this.matV.uniforms.uList.value = t; this.matV.uniforms.uW.value = this.weights; g.morphAttributes = {}; this.listMB = d.byteLength / 1e6;
    // the shadow is cast by the outer surface of the coat: its offset from the skin, along normal, hair direction and across
    const f = new Float32Array(n * 3), N = new THREE.Vector3(), T = new THREE.Vector3(), O = new THREE.Vector3(); for (let i = 0; i < n; i++) { N.fromBufferAttribute(g.attributes.normal, i).normalize(); T.fromBufferAttribute(g.attributes._comb, i); T.addScaledVector(N, -T.dot(N)); O.fromBufferAttribute(g.attributes._off, i); f[3 * i] = O.dot(N); if (T.length() > 1e-4) { T.normalize(); f[3 * i + 1] = O.dot(T); f[3 * i + 2] = O.dot(N.cross(T)); } } g.setAttribute('aOut', new THREE.BufferAttribute(f, 3));
  }
  // ---- pass 1b: smooth normals of the posed surface. The bones alone do not know how the corrective shapes tilt the skin, so every
  // vertex sums the triangles round it (over welded positions, two vertices per triangle, listed once in a texture)
  // The size of that sum against its size at rest tells how far the skin is stretched there: hairs are drawn wider by as much, up to twice, and then longer
  normals() {
    const g = this.skin.geometry, ix = g.index.array, P = g.attributes.position.array, n = this.nv, nt = ix.length / 3, weld = new Uint32Array(n), wm = new Map(), K = 6, T = new Float32Array(W * K * this.rowsV * 4).fill(-1), fan = Array.from({ length: n }, () => []);
    for (let i = 0; i < n; i++) { const k = Math.round(P[3 * i] * 2e5) + ',' + Math.round(P[3 * i + 1] * 2e5) + ',' + Math.round(P[3 * i + 2] * 2e5); if (!wm.has(k)) wm.set(k, i); weld[i] = wm.get(k); }
    for (let t = 0; t < nt; t++) { const v = [ix[3 * t], ix[3 * t + 1], ix[3 * t + 2]]; for (let e = 0; e < 3; e++) fan[weld[v[e]]].push(v[(e + 1) % 3], v[(e + 2) % 3]); }
    for (let i = 0; i < n; i++) { const f = fan[weld[i]], o = ((i / W | 0) * W * K + (i % W) * K) * 4; for (let j = 0; j < Math.min(f.length, K * 4); j++) T[o + j] = f[j]; }
    const O = g.attributes._off.array, A = this.points.geometry.attributes.aList.array, at = (i, k) => P[3 * i + k] + O[3 * i + k];
    for (let i = 0; i < n; i++) { const f = fan[weld[i]], s = [0, 0, 0]; for (let j = 0; j < Math.min(f.length, K * 4); j += 2) { const u = [0, 1, 2].map(k => at(f[j], k) - at(i, k)), v = [0, 1, 2].map(k => at(f[j + 1], k) - at(i, k)); s[0] += u[1] * v[2] - u[2] * v[1]; s[1] += u[2] * v[0] - u[0] * v[2]; s[2] += u[0] * v[1] - u[1] * v[0]; } A[3 * i + 2] = 1 / Math.max(1.6e-5, Math.hypot(...s)); }      // one over the area at rest
    const tx = new THREE.DataTexture(T, W * K, this.rowsV, THREE.RGBAFormat, THREE.FloatType); tx.minFilter = tx.magFilter = THREE.NearestFilter; tx.needsUpdate = true; this.N = target(W, this.rowsV, [THREE.HalfFloatType]);
    this.matN = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, blending: THREE.NoBlending, vertexShader: fsq, fragmentShader: /* glsl */`precision highp float; precision highp int; uniform sampler2D v0,v1,fan; out vec4 o; vec3 P(float i){ int k=int(i+.5); return texelFetch(v0,ivec2(k%${W},k/${W}),0).xyz; }
      void main(){ ivec2 q=ivec2(gl_FragCoord.xy); vec4 b=texelFetch(v1,q,0); vec3 p=texelFetch(v0,q,0).xyz,n=vec3(0.); for(int i=0;i<${K};i++){ vec4 f=texelFetch(fan,ivec2(q.x*${K}+i,q.y),0); if(f.x<-.5) break; n+=cross(P(f.x)-p,P(f.y)-p); if(f.z<-.5) break; n+=cross(P(f.z)-p,P(f.w)-p); }
        float l=length(n); n=l>1e-10?n/l:b.xyz; o=vec4(normalize(n+b.xyz*.12),clamp(l*b.w,.1,8.)); }`, uniforms: { v0: { value: this.V.textures[0] }, v1: { value: this.V.textures[1] }, fan: { value: tx } } });
  }
  // ---- strand table, made once from the vertex attributes: nothing about single hairs is downloaded
  build(mask) {
    const t0 = performance.now(), g = this.skin.geometry, ix = g.index.array, P = g.attributes.position.array, N = g.attributes.normal.array, O = g.attributes._off.array, C = g.attributes._comb.array, Fu = g.attributes._fur.array, Gr = g.attributes._grm.array, UV = g.attributes.uv.array, nt = ix.length / 3, T = this.opt.strands, R = rng(5);
    // patches of about 6 cm: level of detail and culling work per patch
    const key = new Map(), patchOf = new Uint16Array(nt), pw = [], s = .06; this.patches = [];
    for (let t = 0; t < nt; t++) { const a = ix[3 * t], b = ix[3 * t + 1], c = ix[3 * t + 2], q = (P[3 * a] + P[3 * b] + P[3 * c]) / 3, r = (P[3 * a + 1] + P[3 * b + 1] + P[3 * c + 1]) / 3, u = (P[3 * a + 2] + P[3 * b + 2] + P[3 * c + 2]) / 3; const n0 = N[3 * a] , n1 = N[3 * a + 1], n2 = N[3 * a + 2], ax = Math.abs(n0) > Math.abs(n1) ? (Math.abs(n0) > Math.abs(n2) ? 0 : 2) : (Math.abs(n1) > Math.abs(n2) ? 1 : 2), sg = [n0, n1, n2][ax] > 0 ? 1 : 0, k = Math.floor(q / s) + ',' + Math.floor(r / s) + ',' + Math.floor(u / s) + ',' + ax + sg; if (!key.has(k)) { key.set(k, this.patches.length); this.patches.push({ tris: [], w: 0, area: 0, vid: a, len: 0, wid: 0 }); } patchOf[t] = key.get(k); }
    const wt = new Float64Array(nt), ar = new Float64Array(nt); let sum = 0;
    for (let t = 0; t < nt; t++) { const [a, b, c] = [ix[3 * t], ix[3 * t + 1], ix[3 * t + 2]], e = [0, 1, 2].map(i => P[3 * b + i] - P[3 * a + i]), f = [0, 1, 2].map(i => P[3 * c + i] - P[3 * a + i]); const A = .5 * Math.hypot(e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]), L = (Fu[3 * a] + Fu[3 * b] + Fu[3 * c]) / 3; ar[t] = A; wt[t] = L > .0012 ? A * (Gr[3 * a] + Gr[3 * b] + Gr[3 * c]) / 3 : 0; sum += wt[t]; const p = this.patches[patchOf[t]]; if (!wt[t]) continue; p.tris.push(t); p.w += wt[t]; p.area += A; p.len += A * L; }
    // the vertex that stands for a patch when it is culled: the furred one nearest to its middle, looking the way the patch looks
    for (const p of this.patches) { const m = [0, 0, 0], q = [0, 0, 0]; let s = 0; for (const t of p.tris) for (let k = 0; k < 3; k++) { const v = ix[3 * t + k]; for (let i = 0; i < 3; i++) { m[i] += wt[t] * N[3 * v + i]; q[i] += wt[t] * P[3 * v + i]; } s += wt[t]; } if (!s) continue; const l = Math.hypot(...m) || 1; let best = 1e9; for (const t of p.tris) for (let k = 0; k < 3; k++) { const v = ix[3 * t + k]; let d = 0, c = 0; for (let i = 0; i < 3; i++) { d += (P[3 * v + i] - q[i] / s) ** 2; c += N[3 * v + i] * m[i] / l; } const e = Math.sqrt(d) + .06 * (1 - c); if (e < best) { best = e; p.vid = v; } } }
    const cap = Math.ceil(T / SW / 2) * SW * 2, A0 = new Float32Array(cap * 4), A1 = new Float32Array(cap * 4), A2 = new Float32Array(cap * 4), n28 = new Noise3(1), n95 = new Noise3(2), n48 = new Noise3(11), n105 = new Noise3(12), n70 = new Noise3(5), o = [0, 0, 0], o2 = [0, 0, 0], c1 = [0, 0, 0], X = [0, 0, 0], gauss = () => (R() + R() + R() + R() - 2) * 1.73;
    // neighbours of every triangle over welded positions, to walk along the skin from a hair's root to the place under its tip
    const weld = new Uint32Array(this.nv), wm = new Map(); for (let i = 0; i < this.nv; i++) { const k = Math.round(P[3 * i] * 2e5) + ',' + Math.round(P[3 * i + 1] * 2e5) + ',' + Math.round(P[3 * i + 2] * 2e5); if (!wm.has(k)) wm.set(k, i); weld[i] = wm.get(k); }
    const nb = new Int32Array(nt * 3).fill(-1), em = new Map(); for (let t = 0; t < nt; t++) for (let e = 0; e < 3; e++) { const a = weld[ix[3 * t + (e + 1) % 3]], b = weld[ix[3 * t + (e + 2) % 3]], k = Math.min(a, b) * 65536 + Math.max(a, b), o = em.get(k); if (o === undefined) em.set(k, 3 * t + e); else { nb[3 * t + e] = o / 3 | 0; nb[o] = t; } }     // edge e lies opposite corner e
    const walk = (t, x, y, z, out) => { let w0 = 1, u = 0, v = 0, last = -1; for (let s = 0; s < 14; s++) { const a = 3 * ix[3 * t], b = 3 * ix[3 * t + 1], c = 3 * ix[3 * t + 2], ax = P[b] - P[a], ay = P[b + 1] - P[a + 1], az = P[b + 2] - P[a + 2], bx = P[c] - P[a], by = P[c + 1] - P[a + 1], bz = P[c + 2] - P[a + 2], qx = x - P[a], qy = y - P[a + 1], qz = z - P[a + 2], d00 = ax * ax + ay * ay + az * az, d01 = ax * bx + ay * by + az * bz, d11 = bx * bx + by * by + bz * bz, d20 = qx * ax + qy * ay + qz * az, d21 = qx * bx + qy * by + qz * bz, de = d00 * d11 - d01 * d01 || 1e-20; u = (d11 * d20 - d01 * d21) / de; v = (d00 * d21 - d01 * d20) / de; w0 = 1 - u - v; const e = w0 < u ? (w0 < v ? 0 : 2) : (u < v ? 1 : 2), m = Math.min(w0, u, v), n = m < -1e-3 ? nb[3 * t + e] : -1; if (n < 0 || n === last) break; last = t; t = n; } w0 = Math.max(0, w0); u = Math.max(0, u); v = Math.max(0, v); const s = w0 + u + v; out[0] = ix[3 * t]; out[1] = ix[3 * t + 1]; out[2] = ix[3 * t + 2]; out[3] = Math.floor(u / s * 4095) * 4096 + Math.floor(v / s * 4095); }, AM = new Float32Array(cap * 4), AT = new Float32Array(cap * 4), q4 = [0, 0, 0, 0];
    const mk = (u, v) => mask.data[((Math.min(mask.height - 1, Math.max(0, v * mask.height | 0))) * mask.width + Math.min(mask.width - 1, Math.max(0, u * mask.width | 0))) * 4]; let m = 0;
    for (const p of this.patches) {
      p.start = m; const cnt = Math.round(p.w / sum * T * .985), cum = []; let acc = 0; for (const t of p.tris) cum.push(acc += wt[t]); if (!acc) { p.count = 0; continue; }
      for (let i = 0; i < cnt && m < cap; i++) {
        const r = R() * acc; let lo = 0, hi = cum.length - 1; while (lo < hi) { const q = lo + hi >> 1; cum[q] < r ? lo = q + 1 : hi = q; } const t = p.tris[lo], a = ix[3 * t], b = ix[3 * t + 1], c = ix[3 * t + 2]; let u = R(), v = R(); if (u + v > 1) { u = 1 - u; v = 1 - v; } const w = 1 - u - v, mix = (A, k, i) => A[k * a + i] * w + A[k * b + i] * u + A[k * c + i] * v;
        if (mk(mix(UV, 2, 0), mix(UV, 2, 1)) < 64 + R() * 128) continue;
        let L = mix(Fu, 3, 0), H = mix(Fu, 3, 1); if (L < .0012) continue; const rg = mix(Gr, 3, 1); for (let i = 0; i < 3; i++) X[i] = mix(P, 3, i);
        // rest frame: d along the comb, b across, n out
        let n0 = mix(N, 3, 0), n1 = mix(N, 3, 1), n2 = mix(N, 3, 2), l = Math.hypot(n0, n1, n2); n0 /= l; n1 /= l; n2 /= l; let d0 = mix(C, 3, 0), d1 = mix(C, 3, 1), d2 = mix(C, 3, 2), q = d0 * n0 + d1 * n1 + d2 * n2; d0 -= q * n0; d1 -= q * n1; d2 -= q * n2; l = Math.hypot(d0, d1, d2) || 1; d0 /= l; d1 /= l; d2 /= l; const b0 = n1 * d2 - n2 * d1, b1 = n2 * d0 - n0 * d2, b2 = n0 * d1 - n1 * d0;
        // hair kinds: undercoat, coat, guard hairs, strays (same shares as groom.py)
        const kd = R(), under = kd < .3, st = R() < .014 + .016 * rg, lf = under ? .6 + .25 * R() : kd < .97 ? .93 + .11 * R() : 1.06 + .14 * R(); n48.at(X[0] * 48, X[1] * 48, X[2] * 48, o); n105.at(X[0] * 105, X[1] * 105, X[2] * 105, o2); const lift = Math.min(1.9, Math.max(.45, 1 + rg * (.42 * o[0] + .26 * o2[0]))); let ang = (o[1] * .26 + o2[1] * .2) * rg; n28.at(X[0] * 28, X[1] * 28, X[2] * 28, o); ang += o[0] * .104; n95.at(X[0] * 95, X[1] * 95, X[2] * 95, o); ang += o[0] * .15 + gauss() * (st ? .3 : .085);
        L *= lf; { const cs = Math.cos(ang), sn = Math.sin(ang), j = gauss() * .045, lk = mix(Fu, 3, 2); for (const [A, x] of [[AM, .45], [AT, .93]]) { const s = L * (x + j) * lk; walk(t, X[0] + (d0 * cs + b0 * sn) * s, X[1] + (d1 * cs + b1 * sn) * s, X[2] + (d2 * cs + b2 * sn) * s, q4); A.set(q4, 4 * m); } }
        H = Math.min(H * (under ? .35 + .35 * R() : .92 + .11 * R()) * lift * (st ? 1.1 + .4 * R() : 1), L * .92);
        let cd = 0, cb = 0; const add = (sz, amt) => { const dist = cellPoint(X, sz, c1), am = amt * Math.min(1, Math.max(0, 1.25 - dist / (1.1 * sz))) * (st ? .15 : 1), e0 = c1[0] - X[0], e1 = c1[1] - X[1], e2 = c1[2] - X[2]; cd += am * (e0 * d0 + e1 * d1 + e2 * d2); cb += am * (e0 * b0 + e1 * b1 + e2 * b2); }; n70.at(X[0] * 70, X[1] * 70, X[2] * 70, o); const lv = 2 ** Math.round(Math.log2(Math.min(.0036, Math.max(.0011, L * .16)) / .0015)) * .0015, am = .62 * (.75 + .5 * rg) * Math.min(1.1, Math.max(.1, .55 + .5 * o[1])); add(lv, am); add(lv * 2.4, am * .38);
        A0.set([a, b, c, Math.floor(u * 4095) * 4096 + Math.floor(v * 4095)], 4 * m); A1.set([L, H, ang, gauss() * .075 * L], 4 * m); A2.set([cd, cb, (under ? 0 : 2) + (R() < .12 + .16 * rg ? 1 : 0) + .999 * R() * .999, R()], 4 * m); m++;
      }
      p.count = m - p.start; p.len /= p.area; p.dens = p.count / p.area;
    }
    this.count = m; const h = this.rowsS = Math.ceil(m / SW / 2) * 2, tx = A => { const B = new Float32Array(SW * h * 4); for (let k = 0; k < m; k++) { const o = 4 * texel(k); for (let i = 0; i < 4; i++) B[o + i] = A[4 * k + i]; } const t = new THREE.DataTexture(B, SW, h, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true; return t; }; this.tab = [tx(A0), tx(A1), tx(A2)]; this.look = [tx(AM), tx(AT)]; this.buildMs = performance.now() - t0;
    const uvt = new Float32Array(W * this.rowsV * 4); for (let i = 0; i < this.nv; i++) { uvt[4 * i] = UV[2 * i]; uvt[4 * i + 1] = UV[2 * i + 1]; uvt[4 * i + 2] = Fu[3 * i]; uvt[4 * i + 3] = Fu[3 * i + 2]; } this.uvTex = new THREE.DataTexture(uvt, W, this.rowsV, THREE.RGBAFormat, THREE.FloatType); this.uvTex.needsUpdate = true;
  }
  shaders() {
    const { tab } = this, rt = target, HF = THREE.HalfFloatType, V = this.V.textures, NT = this.N.textures[0], common = /* glsl */`precision highp float; precision highp int; ivec2 vq(float i){ int k=int(i+.5); return ivec2(k%${W},k/${W}); } vec2 uvw(float p){ return vec2(floor(p/4096.),mod(p,4096.))/4095.; }`;
    this.rtC = rt(SW, this.rowsS, [THREE.UnsignedByteType, THREE.UnsignedByteType]); this.S = rt(SW, this.rowsS, [THREE.FloatType, HF, HF]);
    // once: colour of every hair at root and tip, from the coat texture at its root
    const pass = (fs, un, vs = fsq) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, blending: THREE.NoBlending, vertexShader: vs, fragmentShader: common + LIGHT + fs, uniforms: un });
    this.matC = pass(/* glsl */`uniform sampler2D t0,t2,tm,tt,uvT,coat; layout(location=0) out vec4 a; layout(location=1) out vec4 b;
      vec3 at(sampler2D tb,ivec2 q){ vec4 s=texelFetch(tb,q,0); vec2 w=uvw(s.w); return textureLod(coat,texelFetch(uvT,vq(s.x),0).xy*(1.-w.x-w.y)+texelFetch(uvT,vq(s.y),0).xy*w.x+texelFetch(uvT,vq(s.z),0).xy*w.y,0.).rgb; }
      void main(){ ivec2 q=ivec2(gl_FragCoord.xy); vec4 r=texelFetch(t2,q,0); vec3 c=at(tm,q),ct=at(tt,q); c=mix(c,vec3(dot(c,vec3(.3,.6,.1))),.10); ct=mix(ct,vec3(dot(ct,vec3(.3,.6,.1))),.10);   // the pattern sits on the surface of the coat: colour under the middle and under the tip, as in groom.py
        float lum=dot(c,vec3(1./3.)),dk=clamp((.13-lum)/.08,0.,1.),wh=smoothstep(.30,.65,lum),tick=mod(floor(r.z),2.);
        vec3 tip=ct*(1.+.04*(1.-dk))*(1.-.62*tick*clamp((lum-.13)/.1,0.,1.)),root=c*mix(mix(vec3(.62,.55,.50),vec3(.95,.93,.90),wh),vec3(1.),dk); a=vec4(sqrt(clamp(root,0.,1.)),dk); b=vec4(sqrt(clamp(tip,0.,1.)),r.z>=2.?1.:0.); }`, { tm: { value: this.look[0] }, tt: { value: this.look[1] }, t2: { value: tab[2] }, uvT: { value: this.uvTex }, coat: { value: this.coat } });
    // every frame, for the strands that are drawn: where the root is and how the hair stands. One flat box covers the strands in use of one patch
    this.matS = pass(/* glsl */`uniform sampler2D t0,t1,v0,v1,v2; layout(location=0) out vec4 a; layout(location=1) out vec4 b; layout(location=2) out vec4 c;
      void main(){ ivec2 q=ivec2(gl_FragCoord.xy); vec4 s=texelFetch(t0,q,0),k=texelFetch(t1,q,0); vec2 w=uvw(s.w); float o=1.-w.x-w.y; ivec2 i=vq(s.x),j=vq(s.y),l=vq(s.z); vec4 e0=texelFetch(v2,i,0),e1=texelFetch(v2,j,0),e2=texelFetch(v2,l,0);
        vec4 n4=texelFetch(v1,i,0)*o+texelFetch(v1,j,0)*w.x+texelFetch(v1,l,0)*w.y; vec3 p0=texelFetch(v0,i,0).xyz,p1=texelFetch(v0,j,0).xyz,p2=texelFetch(v0,l,0).xyz,p=p0*o+p1*w.x+p2*w.y,n=normalize(n4.xyz);
        vec4 e=e0*o+e1*w.x+e2*w.y; vec3 d=e.xyz;
        d=normalize(d-n*dot(n,d)); d=d*cos(k.z)+cross(n,d)*sin(k.z); a=vec4(p,k.x+floor(shadow(p+n*.007,.0045)*15.+.5)+16.*floor(clamp(e.w,0.,1.)*15.+.5)); b=vec4(n,k.y*100.); c=vec4(d*clamp(n4.w/1.15,1.,3.4),k.w*100.); }   // the length of the third vector tells how much more each hair has to cover`, { ...U, t0: { value: tab[0] }, t1: { value: tab[1] }, v0: { value: V[0] }, v1: { value: NT }, v2: { value: V[2] } }, `in vec3 aSpan; void main(){ gl_Position=vec4(mix(aSpan.x,aSpan.y,position.x)/${SW / 2}.-1.,(aSpan.z+position.y)/${(this.rowsS / 4).toFixed(2)}-1.,0.,1.); }`);
    const pg = this.spanGeo = new THREE.InstancedBufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]), 3)); pg.setIndex([0, 1, 2, 0, 2, 3]); this.spanA = new THREE.InstancedBufferAttribute(new Float32Array(3 * this.patches.reduce((s, p) => s + (p.count >> 11) + 2, 0)), 3); this.spanA.setUsage(THREE.DynamicDrawUsage); pg.setAttribute('aSpan', this.spanA); pg.instanceCount = 0; const spans = new THREE.Mesh(pg, this.matS); spans.frustumCulled = false; this.sceneS = new THREE.Scene(); this.sceneS.add(spans);
    this.quad = new THREE.Mesh(new THREE.BufferGeometry(), this.matC); this.quad.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3)); this.quad.frustumCulled = false; this.sceneQ = new THREE.Scene(); this.sceneQ.add(this.quad);
    const arc = /* glsl */`   // same hair arc as groom.py: leaves the skin steeply, then lies along the comb direction
      vec3 arc(vec3 p,vec3 n,vec3 d,float L,float H,float x){ float ln=sqrt(max(L*L-H*H,.1225*L*L)); vec3 q=p+d*ln*pow(x,1.12)+n*H*(1.-pow(1.-x,1.22)); q.z-=.18*L*clamp((L-.016)/.02,0.,1.)*x*x; return q; }`;
    const shade = /* glsl */`
      #define RIM .75
      vec3 furShade(vec3 alb,vec3 T,vec3 n,vec3 V,float t,float sh,float dk,float ao){
        vec3 L=uSunDir; float tl=dot(T,L),stl=sqrt(max(0.,1.-tl*tl)),wr=clamp((dot(n,L)+.28)/1.28,0.,1.),occ=mix(.55,1.,pow(t,.8))*mix(ao*ao,1.,.12); vec3 N=normalize(n+.35*(V-T*dot(V,T)));
        vec3 dif=alb*(hemi(N)*occ+uSunCol*(wr*mix(1.,stl,.55)*mix(.5,1.,t)*mix(.4,1.,ao)*sh/3.1416*1.12)+uFillCol*(clamp((dot(n,uFillDir)+.4)/1.4,0.,1.)*occ/3.1416));
        vec3 h=normalize(L+V); float th=dot(T,h)-.10,s1=pow(max(1.-th*th,0.),60.),th2=dot(T,h)+.16,s2=pow(max(1.-th2*th2,0.),14.); vec3 spec=uSunCol*sh*wr*(.030*(1.+.5*dk)*s1*vec3(1.)+.06*s2*alb*(1.-dk))*(.3+.7*t);
        float tv=dot(T,V); vec3 rf=normalize(reflect(-V,normalize(V-T*tv))); spec+=envSky(rf)*.030*(1.-.55*dk)*(.3+.7*t)*ao;
        float nl=dot(n,L),bk=pow(clamp(dot(-V,L),0.,1.),3.),rim=pow(1.-min(abs(dot(n,V)),1.),3.),seen=max(sh,smoothstep(-.5,-.05,nl)*(1.-smoothstep(.0,.2,nl))); vec3 tt=uSunCol*bk*pow(t,1.3)*(alb*.34*mix(.25,1.,sh)+sqrt(alb)*RIM*rim*seen*mix(.35,1.,ao));      // sun behind: the hairs at the outline let it through. The skin under them hides the sun from their roots, not from their tips
        return dif+spec+tt; }`;
    // ---- hair ribbons, drawn in groups of 64: the list sent for each frame has one entry per group (first strand, how many, which copy, width), and a group that is not full folds its last hairs away
    const K = this.opt.seg, ig = this.geo = new THREE.InstancedBufferGeometry(), idx = [], pv = new Float32Array(G * K * 2 * 3); for (let h = 0; h < G; h++) for (let i = 0; i < K; i++) { const o = 2 * (h * K + i); pv.set([i / (K - 1), -1, h, i / (K - 1), 1, h], o * 3); if (i < K - 1) idx.push(o, o + 1, o + 2, o + 2, o + 1, o + 3); } ig.setAttribute('position', new THREE.BufferAttribute(pv, 3)); ig.setIndex(idx); this.list = new Float32Array(4 * (Math.ceil(Math.max(3e5, this.opt.maxDraw) / G) + 15 * this.patches.length)); this.listA = new THREE.InstancedBufferAttribute(this.list, 4); this.listA.setUsage(THREE.DynamicDrawUsage); ig.setAttribute('aGroup', this.listA); ig.instanceCount = 0;
    const S = this.S.textures, C = this.rtC.textures;
    this.matF = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms: { ...U, s0: { value: S[0] }, s1: { value: S[1] }, s2: { value: S[2] }, t2: { value: tab[2] }, c0: { value: C[0] }, c1: { value: C[1] }, uWidth: { value: .000040 }, uMinPx: { value: .27 } }, vertexShader: common + VIEW + LIGHT + arc + shade + /* glsl */`
      in vec4 aGroup; uniform sampler2D s0,s1,s2,t2,c0,c1; uniform float uWidth,uMinPx; out vec3 vc;
      void main(){ if(position.z>aGroup.y-.5){ vc=vec3(0.); gl_Position=vec4(2.,2.,2.,1.); return; } int k=int(aGroup.x+position.z+.5),ch=int(aGroup.z+.5); ivec2 q=ivec2((k&2047)>>1,((k>>11)<<1)|(k&1)); vec4 a=texelFetch(s0,q,0),b=texelFetch(s1,q,0),c=texelFetch(s2,q,0),r=texelFetch(t2,q,0),ca=texelFetch(c0,q,0),cb=texelFetch(c1,q,0); float pk=floor(a.w),sh=mod(pk,16.)/15.,ao=floor(pk/16.)/15.; a.w-=pk; float x=position.x,vr=fract(r.z)+r.w-1.; vec2 jit=vec2(0.); if(ch>0){ vec3 h=fract(sin(float(k)*vec3(.0129,.0782,.0377)+float(ch)*vec3(2.3,4.1,7.7))*vec3(43.17,151.7,97.3)); jit=(h.xy-.5)*clamp(a.w*.16,.0005,.0022); a.w*=.90+.16*h.z; vr=h.z+h.x-1.; } float L=a.w*(1.+.05*ca.a),H=min(b.w*.01*(1.+.22*ca.a),.95*L); float more=length(c.xyz),wide=min(more,2.); vec3 n=b.xyz,d=c.xyz/more,sd=cross(n,d); L*=more/wide;
        a.xyz+=d*jit.x+sd*jit.y; r.xy*=1.-.6*ca.a; vec3 cl=d*(r.x-.5*jit.x)+sd*(r.y-.5*jit.y+c.w*.01); float e=.06,x1=min(x+e,1.),x0=max(x-e,0.); vec3 p=arc(a.xyz,n,d,L,H,x)+cl*pow(x,1.4),pa=arc(a.xyz,n,d,L,H,x0)+cl*pow(x0,1.4),pb=arc(a.xyz,n,d,L,H,x1)+cl*pow(x1,1.4); vec3 T=normalize(pb-pa),V=viewVec(p),s=cross(T,V); s/=max(length(s),1e-4);
        float px=pxSize(p),w0=uWidth*mix(.8,1.,step(.5,cb.a))*clamp(L/.008,.7,1.3),w=max(w0*aGroup.w,px*uMinPx),av=min(1.,1.6*w0/w); w*=mix(1.,.16,smoothstep(.45,1.,x)); vec3 P=p+s*(w*wide*position.y);
        vec3 alb=mix(ca.rgb*ca.rgb,cb.rgb*cb.rgb,smoothstep(.3,.95,x)); alb*=exp(vr*.24*av); vc=furShade(alb,T,n,V,x,sh,ca.a,ao); gl_Position=projectionMatrix*viewMatrix*vec4(P,1.); }`, fragmentShader: common + LIGHT + /* glsl */`in vec3 vc; out vec4 o; void main(){ o=vec4(encode(vc),1.); }` });
    this.mesh = new THREE.Mesh(ig, this.matF); this.mesh.frustumCulled = false; this.mesh.matrixAutoUpdate = false;
    // ---- shells: used alone for comparison and as the cheapest setting
    const sg = new THREE.InstancedBufferGeometry(), g = this.skin.geometry; sg.setIndex(g.index); sg.setAttribute('position', g.attributes.position); sg.setAttribute('uv', g.attributes.uv); sg.instanceCount = 0; this.shellGeo = sg;
    this.matH = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, v0: { value: V[0] }, v1: { value: NT }, v2: { value: V[2] }, uvT: { value: this.uvTex }, coat: { value: this.coat }, uN: { value: 16 } }, vertexShader: common + VIEW + arc + /* glsl */`
      uniform sampler2D v0,v1,v2,uvT; uniform float uN; out vec3 vR,vP,vn,vd; out vec2 vU; out float vh,vL,vA;
      void main(){ ivec2 q=vq(float(gl_VertexID)); vec4 a=texelFetch(v0,q,0); vA=texelFetch(v2,q,0).w; vec3 n=normalize(texelFetch(v1,q,0).xyz),d=texelFetch(v2,q,0).xyz; d=normalize(d-n*dot(n,d)); float L=texelFetch(uvT,q,0).z; vh=(float(gl_InstanceID)+1.)/uN; float x=1.-pow(1.-vh,1./1.22); vP=arc(a.xyz,n,d,L,a.w,x*.97); vR=position; vn=n; vd=d; vU=uv; vL=L; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.); }`, fragmentShader: common + VIEW + LIGHT + shade + /* glsl */`
      in vec3 vR,vP,vn,vd; in vec2 vU; in float vh,vL,vA; uniform sampler2D coat; out vec4 o; vec3 h3(vec3 p){ p=fract(p*vec3(.1031,.1030,.0973)); p+=dot(p,p.yxz+33.33); return fract((p.xxy+p.yxx)*p.zyx); }
      void main(){ if(vL<.0012) discard; float cs=.00075; vec3 g=vR/cs,i=floor(g); float best=9.; vec3 r=vec3(0.); for(int a=0;a<8;a++){ vec3 c=i+vec3(a&1,(a>>1)&1,a>>2)-step(fract(g),vec3(.5)),h=h3(c+77.); float d=length(g-c-.5-(h-.5)*.7); if(d<best){best=d;r=h;} }
        float top=.55+.45*r.x; if(vh>top||best>.62*(1.05-vh/top)) discard; vec3 c=texture(coat,vU).rgb*exp((r.y-.5)*.4); float lum=dot(c,vec3(1./3.)),dk=clamp((.13-lum)/.08,0.,1.); vec3 T=normalize(vd+vn*(1.-vh)*.8); o=vec4(encode(furShade(c,T,normalize(vn),viewVec(vP),vh,shadow(vP+vn*.004,.0045),dk,vA)),1.); }` });
    this.shellMesh = new THREE.Mesh(sg, this.matH); this.shellMesh.frustumCulled = false; this.shellMesh.matrixAutoUpdate = false;
    this.colored = false;
  }
  setShells(n) { this.shellGeo.instanceCount = n; this.matH.uniforms.uN.value = Math.max(1, n); this.shellMesh.visible = n > 0; }
  // ---- level of detail: every visible patch gets just enough hairs to cover it `layers` times at the current pixel size
  lod(pxOf, facing, budget = this.opt.maxDraw) {
    let need = 0; for (const p of this.patches) { p.n = p.want = 0; if (!p.count) continue; const f = facing(p); if (f < 0) continue; const px = p.px = pxOf(p), w = Math.max(.00004, px * .54); p.n = Math.min(p.count * 14, this.opt.layers * p.area / (Math.max(p.len, .004) * .8 * w)); need += p.n; }
    const k = Math.min(1, budget / need), L = this.list; let m = 0, g = 0; for (const p of this.patches) { const c = Math.floor(p.n * k); if (!c) continue; const have = c * p.len * .8 * Math.max(.00004, p.px * .54) / p.area, wd = Math.min(1.7, Math.max(1, this.opt.layers * .8 / have)); p.want = Math.min(c, p.count); if (p.want > p.have) this.stale = true; m += c; for (let i = 0; i < c;) { const o = i % p.count, n = Math.min(G, c - i, p.count - o); L[g] = p.start + o; L[g + 1] = n; L[g + 2] = Math.floor(i / p.count); L[g + 3] = wd; g += 4; i += n; } }
    this.drawn = m; this.geo.instanceCount = g / 4; this.listA.clearUpdateRanges(); this.listA.addUpdateRange(0, g); this.listA.needsUpdate = true;
  }
  // ---- the passes of one frame. Each target is cleared first, so a tile-based graphics chip does not load the old picture back
  run(scene, target, times = 1) { const r = this.renderer, old = r.getRenderTarget(), ac = r.autoClear; r.autoClear = true; for (let i = 0; i < times; i++) { r.setRenderTarget(target); r.render(scene, this.camV); } r.setRenderTarget(old); r.autoClear = ac; }
  pose(rootMatrix) {
    this.matV.uniforms.uRoot.value.copy(rootMatrix); this.weights.set(this.skin.morphTargetInfluences); this.run(this.sceneV, this.V); this.quad.material = this.matN; this.run(this.sceneQ, this.N); this.stale = true;
    if (!this.colored) { this.quad.material = this.matC; this.run(this.sceneQ, this.rtC); this.colored = true; this.look.forEach(x => x.dispose()); this.look = null; }
  }
  strands() {                                                 // after the shadow map and the choice of hairs; again only when the pose is new or hairs are drawn that were not computed yet
    if (!this.stale) return; const A = this.spanA.array; let n = 0, all = 0; for (const p of this.patches) { p.have = p.want; all += p.want; for (let k = p.start, e = p.start + p.want; k < e;) { const row = k >> 11, z = Math.min(e, row + 1 << 11); A[n] = (k & 2047) >> 1; A[n + 1] = ((z - 1 & 2047) >> 1) + 1; A[n + 2] = row; n += 3; k = z; } }
    this.computed = all; this.spanGeo.instanceCount = n / 3; this.spanA.clearUpdateRanges(); this.spanA.addUpdateRange(0, n); this.spanA.needsUpdate = true; this.run(this.sceneS, this.S, 1 + this.again.table); this.stale = false;
  }
  memoryMB() { const v = W * this.rowsV, s = SW * this.rowsS; return { vertexTextures: v * (16 + 8 + 8 + 16) / 1e6, strandTables: s * 48 / 1e6, strandFrame: s * 32 / 1e6, strandColour: s * 8 / 1e6 }; }
}

// Loads the rigged cheetah, plays its clips by name with real-time fur, and measures where the frame time goes. Behaviour and setting are not here yet.
import * as THREE from 'three';
import { GLTFLoader } from './lib/GLTFLoader.js';
import { OrbitControls } from './lib/OrbitControls.js';
import { Fur } from './fur.js';
import { U, LIGHT, VIEW } from './light.js';
const Q = {                                                // quality settings (budget and reasons in NOTES.md)
  high: { strands: 560000, maxDraw: 300000, seg: 5, layers: 3.8, shells: 0, shadow: 2048, msaa: true, dpr: 1.5 },
  medium: { strands: 330000, maxDraw: 150000, seg: 5, layers: 3.0, shells: 0, shadow: 1024, msaa: true, dpr: 1.5 },
  low: { strands: 200000, maxDraw: 70000, seg: 4, layers: 2.0, shells: 0, shadow: 1024, msaa: true, dpr: 1 } };
const params = new URLSearchParams(location.search), saved = (() => { try { return sessionStorage.getItem('cheetah-quality'); } catch { return null; } })(), quality = Q[params.get('q')] ? params.get('q') : Q[saved] ? saved : matchMedia('(pointer: coarse)').matches ? 'medium' : 'high', q = { ...Q[quality] }, tool = params.has('bare'); for (const k of ['strands', 'maxDraw', 'seg', 'layers', 'shells']) if (params.has(k)) q[k] = +params.get(k);
const canvas = document.querySelector('canvas'), renderer = new THREE.WebGLRenderer({ canvas, antialias: q.msaa, alpha: true, preserveDrawingBuffer: tool, powerPreference: 'high-performance' }); renderer.setClearColor(0, 0); renderer.info.autoReset = false; renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
const status = document.querySelector('#status'), scene = new THREE.Scene(), root = new THREE.Group(); root.rotation.x = Math.PI / 2; scene.add(root); THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const persp = new THREE.PerspectiveCamera(28, 1, .05, 60); persp.up.set(0, 0, 1); persp.position.set(1.7, 3.2, 1.0); const ortho = new THREE.OrthographicCamera(); let cam = persp;
const load = async (u, f) => { const r = await fetch(u); if (!r.ok) throw Error(u); return f(r); };
// the model as .glb, or as base64 text where the host does not serve .glb files
async function bytes(url, text) {
  const r = await fetch(url); if (!r.ok) throw Error(`${url} did not load (${r.status})`);
  const rd = r.body.getReader(), td = new TextDecoder(), parts = []; let n = 0, rest = '';
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    n += value.length; status.textContent = `Loading the cheetah: ${(n / 1e6).toFixed(1)} MB`;
    if (!text) { parts.push(value); continue; }
    const s = rest + td.decode(value, { stream: true }), k = s.length - s.length % 4; rest = s.slice(k);
    const b = atob(s.slice(0, k)), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); parts.push(a);
  }
  return new Blob(parts).arrayBuffer();
}
const loadModel = async () => new GLTFLoader().parseAsync(await (params.has('text') ? bytes('./cheetah-model.txt', true) : bytes('./cheetah.glb').catch(() => bytes('./cheetah-model.txt', true))), '');
const [gltf, meta, maskImg] = await Promise.all([loadModel(), load('./meta.json', r => r.json()), load('./furmask.png', r => r.blob()).then(createImageBitmap)]);
status.textContent = 'Placing hairs'; await new Promise(r => setTimeout(r, 20));
const pix = im => { const c = new OffscreenCanvas(im.width, im.height), x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0); return x.getImageData(0, 0, im.width, im.height); };
const model = gltf.scene; root.add(model); scene.updateMatrixWorld(true); const mesh = {}; model.traverse(o => { if (o.isMesh) { mesh[o.name] = o; o.frustumCulled = false; } });
const skin = mesh.skin || Object.values(mesh).find(m => m.geometry.attributes._comb), coat = skin.material.map; coat.anisotropy = 8; coat.flipY = false; const maskTex = new THREE.Texture(maskImg); maskTex.flipY = false; maskTex.generateMipmaps = true; maskTex.needsUpdate = true;
const fur = new Fur(renderer, skin, coat, pix(maskImg), q); scene.add(fur.mesh, fur.shellMesh); fur.setShells(q.shells);
// ---- surfaces that are not hair share the fur's light
const SKV = /* glsl */`
  #include <common>
  #include <morphtarget_pars_vertex>
  #include <skinning_pars_vertex>
  out vec3 vP,vN; out vec2 vU; out vec3 vR; out float vA; uniform float uUnder;
  #ifdef FURRED
  in vec3 _off,_fur,_grm; uniform highp sampler2D uNrm;
  #elif defined(HASAO)
  in float _ao;
  #endif
  void main(){
    #include <beginnormal_vertex>
    #include <morphinstance_vertex>
    #include <skinbase_vertex>
    #include <skinnormal_vertex>
    #include <begin_vertex>
    #include <morphtarget_vertex>
    #ifdef FURRED
    transformed+=_off+objectNormal*0.; 
    #endif
    #include <skinning_vertex>
    vN=normalize(mat3(modelMatrix)*objectNormal);
    #ifdef FURRED
    vN=normalize(texelFetch(uNrm,ivec2(gl_VertexID%256,gl_VertexID/256),0).xyz);
    #endif
    vec4 w=modelMatrix*vec4(transformed,1.);
    #ifdef FURRED
    w.xyz+=vN*_fur.y*uUnder;
    #endif
    vA=1.;
    #ifdef FURRED
    vA=_grm.z;
    #elif defined(HASAO)
    vA=_ao;
    #endif
    vP=w.xyz; vU=uv; vR=position; gl_Position=projectionMatrix*viewMatrix*w; }`;
const surf = (fs, uniforms, opt = {}) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, uUnder: { value: .3 }, ...uniforms }, vertexShader: SKV, fragmentShader: `precision highp float; in vec3 vP,vN,vR; in vec2 vU; in float vA; out vec4 o;` + VIEW + LIGHT + fs, ...opt });
const matSkin = surf(/* glsl */`uniform sampler2D coat,mask; uniform float uDark;
  float cell(vec3 p){ vec3 i=floor(p),f=p-i; float b=9.; for(int a=0;a<27;a++){ vec3 g=vec3(a%3,(a/3)%3,a/9)-1.,h=fract(sin(vec3(dot(i+g,vec3(127.1,311.7,74.7)),dot(i+g,vec3(269.5,183.3,246.1)),dot(i+g,vec3(113.5,271.9,124.6))))*43758.55)-.5; b=min(b,length(g+.5+h*.8-f)); } return b; }
  void main(){ vec3 c=texture(coat,vU).rgb,V=viewVec(vP),n=normalize(vN); float m=smoothstep(.35,.65,texture(mask,vU).r),sh=shadow(vP+n*.004,.004);
    if(m<.98){ vec3 q=vR/.00085; float e=.35,b=cell(q); vec3 g=vec3(cell(q+vec3(e,0,0)),cell(q+vec3(0,e,0)),cell(q+vec3(0,0,e)))-b; n=normalize(n+(g-n*dot(g,n))*.55*(1.-m)); }      // pebbled leather
    float nl=max(dot(n,uSunDir),0.); float A2=vA*vA; vec3 lit=hemi(n)*A2+uSunCol*nl*sh*vA/3.1416+uFillCol*max(dot(n,uFillDir),0.)*vA/3.1416; vec3 fu=c*uDark*lit; vec3 le=c*lit+uSunCol*ggx(n,V,uSunDir,.30)*sh*vA+envSky(reflect(-V,n))*(.03+.5*pow(1.-max(dot(n,V),.24),5.))*A2; o=vec4(encode(mix(le,fu,m)),1.); }`, { uNrm: { value: fur.rtN.textures[0] }, coat: { value: coat }, mask: { value: maskTex }, uDark: { value: .55 } }, { defines: { FURRED: 1 } });
const flat = (c, r, ao) => surf(/* glsl */`uniform vec3 uCol; uniform float uRough; void main(){ vec3 n=normalize(vN),V=viewVec(vP); if(dot(n,V)<0.) n=-n; float sh=shadow(vP+n*.003,.003); float A2=vA*vA; vec3 lit=hemi(n)*A2+uSunCol*max(dot(n,uSunDir),0.)*sh*vA/3.1416+uFillCol*max(dot(n,uFillDir),0.)*vA/3.1416; o=vec4(encode(uCol*lit+uSunCol*ggx(n,V,uSunDir,uRough)*sh*vA+envSky(reflect(-V,n))*(.03+.5*pow(1.-max(dot(n,V),0.),5.))*(1.-uRough)*A2),1.); }`, { uCol: { value: c }, uRough: { value: r } }, { side: THREE.DoubleSide, defines: ao ? { HASAO: 1 } : {} });
const matIris = m => surf(/* glsl */`uniform sampler2D map; void main(){ vec3 n=normalize(vN); vec3 c=texture(map,vU).rgb*mix(.38,1.,smoothstep(.20,.50,vU.y));  o=vec4(encode(c*(hemi(n)*.50*(.35+.65*vA)+uSunCol*max(dot(n,uSunDir),0.)*shadow(vP+n*.003,.0025)*.5/3.1416+uFillCol*.2)),1.); }`, { map: { value: m } });
const matCornea = surf(/* glsl */`void main(){ vec3 n=normalize(vN),V=viewVec(vP),r=reflect(-V,n); float f=(.028+.97*pow(1.-max(dot(n,V),0.),5.))*(1.-smoothstep(.255,.31,length(vU-.5))); vec3 e=mix(uGround*.32,uSky*1.5,smoothstep(.22,.42,r.z))+uSky*3.*smoothstep(.52,.70,r.z)*(1.-smoothstep(.80,.93,r.z)); vec3 cd=normalize(uSunDir+uViewDir*1.2+vec3(0,0,.7)); e+=vec3(26.)*smoothstep(.9985,.9993,dot(r,cd)); vec3 a=encode(e*f); o=vec4(a,max(f*.5,max(a.r,max(a.g,a.b))*.6)); }`, {}, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor, depthWrite: false });
const depthMat = new Map();
for (const m of Object.values(mesh)) { const n = m.material.name, s = m.material; m.userData.src = n; m.material = m === skin ? matSkin : n === 'iris' ? matIris(s.map) : n === 'cornea' ? matCornea : flat(s.color.clone(), n === 'whisker' ? .5 : s.roughness, !!m.geometry.attributes._ao); }
// ---- sun shadow: one depth pass of the skinned outer surface
const sunCam = new THREE.OrthographicCamera(-1.1, 1.1, 1.1, -1.1, .1, 8), shRT = new THREE.WebGLRenderTarget(q.shadow, q.shadow, { depthTexture: new THREE.DepthTexture(q.shadow, q.shadow, THREE.FloatType) }); shRT.depthTexture.format = THREE.DepthFormat; U.uShadow.value = shRT.depthTexture; const dm = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
function shadowPass(c) { const t = c || new THREE.Vector3(-.0, 0, .45); sunCam.position.copy(t).addScaledVector(U.uSunDir.value, 4); sunCam.up.set(0, 1, 0); if (Math.abs(U.uSunDir.value.y) > .9) sunCam.up.set(1, 0, 0); sunCam.lookAt(t); sunCam.updateMatrixWorld(); sunCam.updateProjectionMatrix(); U.uShadowM.value.multiplyMatrices(sunCam.projectionMatrix, sunCam.matrixWorldInverse); const hid = [fur.mesh, fur.shellMesh, ...Object.values(mesh).filter(m => /cornea|whisker/.test(m.userData.src))], v = hid.map(o => o.visible); hid.forEach(o => o.visible = false); scene.overrideMaterial = dm; renderer.setRenderTarget(shRT); renderer.clear(); renderer.render(scene, sunCam); renderer.setRenderTarget(null); scene.overrideMaterial = null; hid.forEach((o, i) => o.visible = v[i]); }
// ---- still poses (one per frame of the pose animations) and clips (one animation each, bones and corrective weights together)
const clipOf = meta.clips || {}, mixer = new THREE.AnimationMixer(model), poseMixer = new THREE.AnimationMixer(model), stills = gltf.animations.filter(a => !clipOf[a.name]), start = Math.min(...stills.flatMap(a => a.tracks.map(t => t.times[0]))); let poseOn = false;
function setPose(n) { if (!poseOn) { mixer.stopAllAction(); stills.forEach(a => poseMixer.clipAction(a).play()); poseOn = true; } poseMixer.setTime(start + meta.poses.indexOf(n) / meta.fps + 1e-4); model.updateMatrixWorld(true); dirty = true; }
const acts = {}; for (const a of gltf.animations) if (clipOf[a.name]) { const c = acts[a.name] = mixer.clipAction(a); if (!clipOf[a.name].loop) { c.setLoop(THREE.LoopOnce); c.clampWhenFinished = true; } }
const THEN = { sit: 'sit_idle', look: 'idle', up_sit: 'idle' }, seated = n => n === 'sit' || n === 'sit_idle', gait = n => (clipOf[n] || {}).speed > 0;
let now = null, queued = null, rate = 1, travel = 0; const fading = [];
function start_(n, fade) {                                  // cross-fade to clip n; two gaits keep the phase of the stride
  if (poseOn) { poseMixer.stopAllAction(); poseOn = false; }
  const a = acts[n], b = now && acts[now]; if (!a || n === now) return; a.reset(); if (b && gait(n) && gait(now)) a.time = b.time / b.getClip().duration * a.getClip().duration; a.setEffectiveWeight(1).play();
  if (b) { a.crossFadeFrom(b, fade, false); if (clipOf[now].shift) fading.push({ a: b, left: clipOf[now].shift, w: 1 }); } now = n; onclip(n);
}
function play(n) { queued = null; if (n === now || !acts[n]) return; if (seated(now) && !seated(n) && n !== 'up_sit' && acts.up_sit) { queued = n; start_('up_sit', .3); } else start_(n, gait(n) && gait(now) ? .5 : .35); need = true; }
let onclip = () => {};
function advance(dt) {
  mixer.update(dt * rate); let v = 0, s = 0; for (const n in acts) { const a = acts[n], w = a.isRunning() || a.paused ? a.getEffectiveWeight() : 0; v += w * clipOf[n].speed; s += w; } if (s > 0) travel += v / s * dt * rate;
  for (let i = fading.length; i--;) { const f = fading[i], w = Math.min(f.w, f.a.getEffectiveWeight()); travel += f.left * (f.w - w); f.w = w; if (w <= 0) fading.splice(i, 1); }      // a clip that ends further forward hands its place over to the ground
  const c = acts[now], d = c && c.getClip().duration; if (c && THEN[now] && c.time > d - .3 * (now === 'sit' ? .5 : 1)) { const n = queued || THEN[now]; queued = null; start_(n, .3); }
  model.updateMatrixWorld(true); dirty = true;
}
// ---- plain ground, moving under the animal
const ground = new THREE.Mesh(new THREE.CircleGeometry(16, 48), new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, uGo: { value: 0 }, uFar: { value: new THREE.Color(.655, .643, .549) } }, vertexShader: `out vec3 vP; void main(){ vec4 w=modelMatrix*vec4(position,1.); vP=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
  fragmentShader: `precision highp float; in vec3 vP; out vec4 o; uniform float uGo; uniform vec3 uFar;` + LIGHT + /* glsl */`
  float h2(vec2 i,float n){ i=mod(i,n); return fract(sin(dot(i,vec2(127.1,311.7)))*43758.5453); }
  float ns(vec2 p,float n){ vec2 i=floor(p),f=p-i; f=f*f*(3.-2.*f); return mix(mix(h2(i,n),h2(i+vec2(1,0),n),f.x),mix(h2(i+vec2(0,1),n),h2(i+vec2(1,1),n),f.x),f.y); }
  void main(){ vec2 p=vP.xy+vec2(uGo,0.); float d=length(vP.xy),px=length(fwidth(vP.xy)),a=ns(p*1.5,48.),b=ns(p*7.,224.); b=mix(b,.5,smoothstep(.02,.12,px)); float c=ns(p*36.,1152.),e=ns(p*110.,3520.); c=mix(c,.5,smoothstep(.006,.03,px)); e=mix(e,.5,smoothstep(.002,.010,px));
    vec3 col=mix(vec3(.30,.235,.150),vec3(.42,.335,.205),a*.6+b*.4)*(.72+.34*c+.24*e); float st=smoothstep(.80,.86,ns(p*19.+7.,608.))*(1.-smoothstep(.01,.04,px)); col=mix(col,vec3(.50,.45,.36)*(.7+.5*e),st*.6);
    float under=1.-.45*exp(-vP.x*vP.x/.36-vP.y*vP.y/.045); vec3 n=vec3(0,0,1),lit=hemi(n)*under+uSunCol*max(uSunDir.z,0.)*shadow(vP,.004)/3.1416; o=vec4(mix(encode(col*lit),uFar,smoothstep(3.5,13.,d)),1.); }` })); ground.visible = false; scene.add(ground);
// test poses straight from the Python rig: one 4x4 (row-major, z-up, relative to rest) per bone, plus corrective weights
function setSkin(s) { const sk = skin.skeleton, m = new THREE.Matrix4(), rr = root.matrixWorld; scene.matrixWorldAutoUpdate = false; sk.bones.forEach((b, i) => { const a = s.M[b.name]; b.matrixWorld.copy(sk.boneInverses[i]).invert().premultiply(rr).premultiply(m.set(...a)); }); const d = skin.morphTargetDictionary; for (const k in d) skin.morphTargetInfluences[d[k]] = s.ks[k] || 0; dirty = true; }
// the 4096 coat map is needed once, to colour the hairs; the skin under the fur then keeps a 2048 copy (22 MB on the GPU instead of 89)
let coatSmall = null; const off = { normals: false, shadow: false }; function shrinkCoat() { const c = document.createElement('canvas'); c.width = c.height = 2048; const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(coat.image, 0, 0, 2048, 2048); coatSmall = new THREE.CanvasTexture(c); coatSmall.flipY = false; coatSmall.anisotropy = 8; coatSmall.colorSpace = coat.colorSpace; matSkin.uniforms.coat.value = fur.matH.uniforms.coat.value = coatSmall; coat.dispose(); }
let dirty = true, W, H, stats = {}; const js = { animation: 0, passes: 0, detail: 0, draw: 0 }; const c0 = new THREE.Vector3(), n0 = new THREE.Vector3(), fr = new THREE.Frustum(), pm = new THREE.Matrix4(), sp = new THREE.Sphere();
let pr = null; const pv = [];                               // patch centres on the CPU: rest pose moved by the main bone of the patch, good enough for detail levels
for (const p of fur.patches) { const g = skin.geometry, v = p.vid, si = g.attributes.skinIndex, sw = g.attributes.skinWeight; let b = 0; for (let k = 1; k < 4; k++) if (sw.getComponent(v, k) > sw.getComponent(v, b)) b = k; pv.push({ bone: si.getComponent(v, b), p: new THREE.Vector3().fromBufferAttribute(g.attributes.position, v), n: new THREE.Vector3().fromBufferAttribute(g.attributes.normal, v), w: new THREE.Vector3(), wn: new THREE.Vector3() }); }
function movePatches() { const m = new THREE.Matrix4(); for (const p of pv) { m.multiplyMatrices(skin.skeleton.bones[p.bone].matrixWorld, skin.skeleton.boneInverses[p.bone]).multiply(skin.bindMatrix); p.w.copy(p.p).applyMatrix4(m); p.wn.copy(p.n).transformDirection(m); } }
function draw() {
  const t0 = performance.now(); renderer.info.reset(); cam.updateMatrixWorld(); U.uCam.value.setFromMatrixPosition(cam.matrixWorld); cam.getWorldDirection(U.uViewDir.value).negate(); U.uOrtho.value = cam.isOrthographicCamera ? 1 : 0; U.uPx.value = cam.isOrthographicCamera ? (cam.top - cam.bottom) / cam.zoom / H : 2 * Math.tan(cam.fov * Math.PI / 360) / H;
  if (dirty) { if (!off.shadow) shadowPass(); fur.update(skin.matrixWorld, off.normals); movePatches(); dirty = false; if (!coatSmall) shrinkCoat(); } const t1 = performance.now();
  fr.setFromProjectionMatrix(pm.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)); fur.patches.forEach((p, i) => p.m = pv[i]); const E = U.uCam.value, D = U.uViewDir.value;
  if (q.layers > 0) fur.lod(p => U.uOrtho.value ? U.uPx.value : U.uPx.value * Math.max(.03, c0.subVectors(E, p.m.w).dot(D)), p => { sp.center.copy(p.m.w); sp.radius = .07; if (!fr.intersectsSphere(sp)) return -1; const v = U.uOrtho.value ? D : n0.subVectors(E, p.m.w).normalize(); return p.m.wn.dot(v) + (params.has('nocull') ? 9 : .72); }); else { fur.drawn = 0; fur.geo.instanceCount = 0; }
  const t2 = performance.now(); ground.material.uniforms.uGo.value = travel % 32; renderer.setRenderTarget(null); renderer.clear(); renderer.render(scene, cam); const t3 = performance.now(); js.passes = t1 - t0; js.detail = t2 - t1; js.draw = t3 - t2; stats = { calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, hairs: fur.drawn, table: fur.count, shells: fur.shellGeo.instanceCount, buildMs: Math.round(fur.buildMs), textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries, mem: fur.memoryMB(), skinTris: skin.geometry.index.count / 3, skinVerts: fur.nv, patches: fur.patches.length, q };
}
function size(w, h, dpr) { W = w; H = h; renderer.setPixelRatio(dpr); renderer.setSize(w, h, false); H = h * dpr; }
const ctl = new OrbitControls(persp, canvas); ctl.target.set(-.02, 0, .45); ctl.minDistance = .4; ctl.maxDistance = 12; ctl.addEventListener('change', () => need = true); let need = true, live = true;
const fit = () => { const w = innerWidth, h = innerHeight; size(w, h, Math.min(devicePixelRatio, q.dpr)); persp.aspect = w / h; persp.near = .05; persp.far = 60; persp.updateProjectionMatrix(); need = true; };
// same light description as the Cycles jobs
function setLight(L, R) { const v = k => new THREE.Vector3(...k), f = (k, o) => o.copy(R ? new THREE.Vector3().addScaledVector(R[0], k[0]).addScaledVector(R[1], k[1]).addScaledVector(R[2], k[2]) : v(k)).normalize(); f(L.keydir || [.3, .4, .85], U.uSunDir.value); U.uSunCol.value.setRGB(...(L.keycol || [1, .93, .82])).multiplyScalar(L.key ?? 3); U.uSky.value.setRGB(...(L.skycol || [.62, .72, .86])).multiplyScalar(L.sky ?? .8); U.uGround.value.setRGB(...(L.ground || [.2, .17, .11])).multiplyScalar(L.sky ?? .8); f(L.filldir || [.9, .1, .6], U.uFillDir.value); U.uFillCol.value.setRGB(...(L.fillcol || [.8, .88, 1])).multiplyScalar(L.fill ?? .3); U.uContrast.value = L.contrast ?? 1; U.uShadowOn.value = (L.soft ?? .02) > .3 ? 0 : 1; dirty = true; }
window.CH = { verts() { const n = fur.rtV.width * fur.rtV.height * 4, a = new Float32Array(n); renderer.readRenderTargetPixels(fur.rtV, 0, 0, fur.rtV.width, fur.rtV.height, a, undefined, 0); return Array.from(a.subarray(0, fur.nv * 4)); }, THREE, U, fur, q, meta, setPose, setLight, matSkin, play, acts, mixer, js, off, ground, seek(n, t) { mixer.stopAllAction(); now = null; start_(n, 0); acts[n].time = t; mixer.update(0); model.updateMatrixWorld(true); scene.matrixWorldAutoUpdate = true; dirty = true; draw(); }, stats: () => stats, renderer, persp, ctl,
  shot(j) {                                                 // j: a Cycles job {pose name, cam, light, w, h}
    live = false; ground.visible = false; renderer.setClearColor(0, 0); size(j.w, j.h, j.dpr || 1); const c = j.cam, loc = new THREE.Vector3(...c.loc), tg = new THREE.Vector3(...c.target); let X, Y, Z; if (c.R) { X = new THREE.Vector3(c.R[0][0], c.R[1][0], c.R[2][0]); Y = new THREE.Vector3(c.R[0][1], c.R[1][1], c.R[2][1]); Z = new THREE.Vector3(c.R[0][2], c.R[1][2], c.R[2][2]); } else { Z = loc.clone().sub(tg).normalize(); X = new THREE.Vector3(0, 0, 1).cross(Z); if (X.length() < .05) X.set(0, 1, 0); X.normalize(); Y = Z.clone().cross(X); }
    if (c.ortho) { cam = ortho; const s = c.ortho / Math.max(j.w, j.h) / 2, a = j.w * s, b = j.h * s; Object.assign(ortho, { left: -a, right: a, top: b, bottom: -b, near: .01, far: 60, zoom: 1 }); if (c.sx || c.sy) { const k = c.ortho; ortho.left += (c.sx || 0) * k; ortho.right += (c.sx || 0) * k; ortho.top += (c.sy || 0) * k; ortho.bottom += (c.sy || 0) * k; } } else { cam = persp; persp.aspect = j.w / j.h; persp.fov = 2 * Math.atan(36 / 2 / c.lens * (j.w >= j.h ? j.h / j.w : 1)) * 180 / Math.PI; if (c.sx || c.sy) persp.setViewOffset(j.w, j.h, (c.sx || 0) * Math.max(j.w, j.h), -(c.sy || 0) * Math.max(j.w, j.h), j.w, j.h); else persp.clearViewOffset(); }
    if (cam === persp) { const D = loc.distanceTo(tg); persp.near = Math.max(.01, D - 3); persp.far = D + 3; } cam.matrixAutoUpdate = false; if (c.roll) { const a = c.roll * Math.PI / 180; const x2 = X.clone().multiplyScalar(Math.cos(a)).addScaledVector(Y, Math.sin(a)); Y = Y.multiplyScalar(Math.cos(a)).addScaledVector(X, -Math.sin(a)); X = x2; } cam.matrix.makeBasis(X, Y, Z).setPosition(loc); cam.matrixWorldNeedsUpdate = true; cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
    const vd = loc.clone().sub(tg).normalize(), rt = new THREE.Vector3(0, 0, 1).cross(vd); if (rt.length() < .05) rt.set(0, 1, 0); rt.normalize(); setLight(j.light || {}, [rt, vd.clone().cross(rt), vd]); scene.matrixWorldAutoUpdate = true; if (j.skin) setSkin(j.skin); else setPose(j.poseName || 'rest'); draw(); return canvas.toDataURL('image/png'); } };
if (!tool) (await import('./page.js')).page({ params, quality, q, meta, acts, play, advance, draw, fit, setLight, ctl, persp, ground, renderer, fur, js, off, status, stats: () => stats, setRate(r) { rate = r; }, onClip(f) { onclip = f; }, redraw: () => need, clear: () => { need = false; }, live: () => live });
status.textContent = ''; window.READY = true;

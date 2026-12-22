// Loads the rigged cheetah, plays its clips by name with real-time fur on a dry plain, and measures where the frame time goes. Behaviour is not here yet.
import * as THREE from 'three';
import { GLTFLoader } from './lib/GLTFLoader.js';
import { OrbitControls } from './lib/OrbitControls.js';
import { Fur } from './fur.js';
import { U, LIGHT, VIEW } from './light.js';
import { Savanna, MOUND, topAt } from './savanna.js';
import { Camera } from './camera.js';
import { STEPS, NAMED } from './quality.js';
import { Steer } from './steer.js';
import { Life, Pose } from './life.js';
import { Brain, Land } from './brain.js';
const params = new URLSearchParams(location.search), tool = params.has('bare'), coarse = matchMedia('(pointer: coarse)').matches, wish = NAMED[params.get('q')] === undefined ? 'auto' : params.get('q');
// The strand table is made once and serves every quality step. When more hairs are drawn than it holds, some are drawn twice, slightly moved
const q = { ...STEPS[NAMED[wish] ?? (tool ? NAMED.high : NAMED.medium)], strands: tool ? { medium: 330000, low: 200000 }[wish] || 560000 : coarse ? 330000 : 560000, seg: tool && wish === 'low' ? 4 : 5, shells: 0 }; for (const k of ['strands', 'maxDraw', 'seg', 'layers', 'shells', 'grass']) if (params.has(k)) q[k] = +params.get(k);
const canvas = document.querySelector('canvas'), renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: tool, preserveDrawingBuffer: tool, powerPreference: 'high-performance' }); renderer.setClearColor(0, tool ? 0 : 1); renderer.info.autoReset = false; renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
const status = document.querySelector('#status'), scene = new THREE.Scene(), root = new THREE.Group(); root.rotation.x = Math.PI / 2; scene.add(root); THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const persp = new THREE.PerspectiveCamera(28, 1, .1, 1600); persp.up.set(0, 0, 1); persp.position.set(1.7, 3.2, 1.0); const ortho = new THREE.OrthographicCamera(); let cam = persp;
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
  out vec3 vP,vN; out vec2 vU; out vec3 vR; out float vA;
  #ifdef HASAO
  in float _ao;
  #endif
  void main(){
    #include <beginnormal_vertex>
    #include <morphinstance_vertex>
    #include <skinbase_vertex>
    #include <skinnormal_vertex>
    #include <begin_vertex>
    #include <morphtarget_vertex>
    #include <skinning_vertex>
    vN=normalize(mat3(modelMatrix)*objectNormal);
    vec4 w=modelMatrix*vec4(transformed,1.);
    vA=1.;
    #ifdef HASAO
    vA=_ao;
    #endif
    vP=w.xyz; vU=uv; vR=position; gl_Position=projectionMatrix*viewMatrix*w; }`;
// One set of bones for all parts, sent once per frame, into three textures in turn. Left to itself three.js sends them again for every
// render call, into the texture the graphics chip is still reading for the call before,
// and has to wait for it: on a phone that cost 13 of 60 frames per second
const bones = skin.skeleton, send = THREE.Skeleton.prototype.update; for (const m of Object.values(mesh)) if (m.isSkinnedMesh && m.skeleton !== bones) { if (m.skeleton.bones.length !== bones.bones.length || m.skeleton.bones.some((b, i) => b !== bones.bones[i] || !b0(m.skeleton.boneInverses[i], bones.boneInverses[i]))) throw Error('parts of the model use different bones'); m.skeleton = bones; }
function b0(a, b) { return a.elements.every((x, i) => Math.abs(x - b.elements[i]) < 1e-5); }
bones.computeBoneTexture(); const ring = [bones.boneTexture, ...[1, 2].map(() => { const t = bones.boneTexture.clone(); t.needsUpdate = true; return t; })]; let turn = 0; bones.update = () => {}; const sendBones = () => { bones.boneTexture = ring[turn = (turn + 1) % 3]; send.call(bones); };
const surf = (fs, uniforms, opt = {}) => new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...U, ...uniforms }, vertexShader: SKV, fragmentShader: `precision highp float; in vec3 vP,vN,vR; in vec2 vU; in float vA; out vec4 o;` + VIEW + LIGHT + fs, ...opt });
// the skin under the fur is drawn from the posed textures: no second round of skinning
const BODYV = /* glsl */`in vec3 _fur,_grm; uniform highp sampler2D uPos,uNrm; out vec3 vP,vN,vR; out vec2 vU; out float vA,vS;
  void main(){ ivec2 q=ivec2(gl_VertexID%256,gl_VertexID/256); vec4 n=texelFetch(uNrm,q,0); vS=smoothstep(1.6,2.8,n.w)*smoothstep(.018,.026,_fur.x); vN=normalize(n.xyz); vP=texelFetch(uPos,q,0).xyz+vN*_fur.y*.3; vA=_grm.z; vU=uv; vR=position; gl_Position=projectionMatrix*viewMatrix*vec4(vP,1.); }`;
const matSkin = surf(/* glsl */`uniform sampler2D coat,mask; uniform float uDark; in float vS;
  float cell(vec3 p){ vec3 i=floor(p),f=p-i; float b=9.; for(int a=0;a<27;a++){ vec3 g=vec3(a%3,(a/3)%3,a/9)-1.,h=fract(sin(vec3(dot(i+g,vec3(127.1,311.7,74.7)),dot(i+g,vec3(269.5,183.3,246.1)),dot(i+g,vec3(113.5,271.9,124.6))))*43758.55)-.5; b=min(b,length(g+.5+h*.8-f)); } return b; }
  void main(){ vec3 c=mix(texture(coat,vU).rgb,textureLod(coat,vU,BLUR).rgb,vS),V=viewVec(vP),n=normalize(vN); float m=smoothstep(.35,.65,texture(mask,vU).r),sh=shadow(vP+n*.004,.004);
    if(m<.98){ vec3 q=vR/.00085; float e=.35,b=cell(q); vec3 g=vec3(cell(q+vec3(e,0,0)),cell(q+vec3(0,e,0)),cell(q+vec3(0,0,e)))-b; n=normalize(n+(g-n*dot(g,n))*.55*(1.-m)); }      // pebbled leather
    float nl=max(dot(n,uSunDir),0.); float A2=vA*vA; vec3 lit=hemi(n)*A2+uSunCol*nl*sh*vA/3.1416+uFillCol*max(dot(n,uFillDir),0.)*vA/3.1416; vec3 fu=c*uDark*lit; vec3 le=c*lit+uSunCol*ggx(n,V,uSunDir,.30)*sh*vA+envSky(reflect(-V,n))*(.03+.5*pow(1.-max(dot(n,V),.24),5.))*A2; o=vec4(encode(mix(le,fu,m)),1.); }`, { uPos: { value: null }, uNrm: { value: null }, coat: { value: coat }, mask: { value: maskTex }, uDark: { value: .55 } }, { vertexShader: BODYV, defines: { BLUR: (Math.log2(coat.image.width) - 6.3).toFixed(1) } });      // where the skin under long hair is stretched its painted spots fade, so none shows sharp between the hairs
const flat = (c, r, ao) => surf(/* glsl */`uniform vec3 uCol; uniform float uRough; void main(){ vec3 n=normalize(vN),V=viewVec(vP); if(dot(n,V)<0.) n=-n; float sh=shadow(vP+n*.003,.003); float A2=vA*vA; vec3 lit=hemi(n)*A2+uSunCol*max(dot(n,uSunDir),0.)*sh*vA/3.1416+uFillCol*max(dot(n,uFillDir),0.)*vA/3.1416; o=vec4(encode(uCol*lit+uSunCol*ggx(n,V,uSunDir,uRough)*sh*vA+envSky(reflect(-V,n))*(.03+.5*pow(1.-max(dot(n,V),0.),5.))*(1.-uRough)*A2),1.); }`, { uCol: { value: c }, uRough: { value: r } }, { side: THREE.DoubleSide, defines: ao ? { HASAO: 1 } : {} });
const matIris = m => surf(/* glsl */`uniform sampler2D map; void main(){ vec3 n=normalize(vN); vec3 c=texture(map,vU).rgb*mix(.38,1.,smoothstep(.20,.50,vU.y));  o=vec4(encode(c*(hemi(n)*.50*(.35+.65*vA)+uSunCol*max(dot(n,uSunDir),0.)*shadow(vP+n*.003,.0025)*.5/3.1416+uFillCol*.2)),1.); }`, { map: { value: m } });
const matCornea = surf(/* glsl */`void main(){ vec3 n=normalize(vN),V=viewVec(vP),r=reflect(-V,n); float f=(.028+.97*pow(1.-max(dot(n,V),0.),5.))*(1.-smoothstep(.255,.31,length(vU-.5))); vec3 e=mix(uGround*.32,uSky*1.5,smoothstep(.22,.42,r.z))+uSky*3.*smoothstep(.52,.70,r.z)*(1.-smoothstep(.80,.93,r.z)); vec3 cd=normalize(uSunDir+uViewDir*1.2+vec3(0,0,.7)); e+=vec3(26.)*smoothstep(.9985,.9993,dot(r,cd)); vec3 a=encode(e*f); o=vec4(a,max(f*.5,max(a.r,max(a.g,a.b))*.6)); }`, {}, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor, depthWrite: false });
for (const m of Object.values(mesh)) { const n = m.material.name, s = m.material; m.userData.src = n; m.material = m === skin ? matSkin : n === 'iris' ? matIris(s.map) : n === 'cornea' ? matCornea : flat(s.color.clone(), n === 'whisker' ? .5 : s.roughness, !!m.geometry.attributes._ao); }
// ---- sun shadow: the posed outer surface of the coat, and the claws, lips and eyes with their own bones
const sunMap = new THREE.WebGLRenderTarget(q.shadow, q.shadow, { format: THREE.RedFormat, depthTexture: new THREE.DepthTexture(q.shadow, q.shadow, THREE.FloatType) }); sunMap.depthTexture.format = THREE.DepthFormat; const sunCam = new THREE.OrthographicCamera(-1.1, 1.1, 1.1, -1.1, .1, 8), casters = new THREE.Scene(), dm = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
const matCast = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, colorWrite: false, side: THREE.DoubleSide, uniforms: { v0: { value: null }, v1: { value: null }, v2: { value: null } }, fragmentShader: 'void main(){}', vertexShader: `in vec3 aOut; uniform highp sampler2D v0,v1,v2;
  void main(){ ivec2 q=ivec2(gl_VertexID%256,gl_VertexID/256); vec3 n=texelFetch(v1,q,0).xyz,t=texelFetch(v2,q,0).xyz; t-=n*dot(n,t); t/=max(length(t),1e-5); vec3 p=texelFetch(v0,q,0).xyz-n*aOut.x-t*aOut.y-cross(n,t)*aOut.z; gl_Position=projectionMatrix*viewMatrix*vec4(p,1.); }` });
casters.matrixWorldAutoUpdate = false; casters.children = Object.values(mesh).filter(m => !/cornea|whisker/.test(m.userData.src));
function shadowPass(times) {
  const V = fur.V.textures, C = matCast.uniforms, own = casters.children.map(m => m.material); sunCam.position.set(0, 0, .45).addScaledVector(U.uSunDir.value, 4); sunCam.up.set(0, 1, 0); if (Math.abs(U.uSunDir.value.y) > .9) sunCam.up.set(1, 0, 0); sunCam.lookAt(0, 0, .45); sunCam.updateMatrixWorld(); sunCam.updateProjectionMatrix(); U.uShadowM.value.multiplyMatrices(sunCam.projectionMatrix, sunCam.matrixWorldInverse); U.uShadow.value = sunMap.depthTexture;
  C.v0.value = V[0]; C.v1.value = V[1]; C.v2.value = V[2]; casters.children.forEach(m => { m.material = m === skin ? matCast : dm; }); for (let i = 0; i < times; i++) { renderer.setRenderTarget(sunMap); renderer.clear(); renderer.render(casters, sunCam); } renderer.setRenderTarget(null); casters.children.forEach((m, i) => { m.material = own[i]; });
}
// ---- still poses (one per frame of the pose animations) and clips (one animation each, bones and corrective weights together)
const clipOf = meta.clips || {}, mixer = new THREE.AnimationMixer(model), poseMixer = new THREE.AnimationMixer(model), stills = gltf.animations.filter(a => !clipOf[a.name]), start = Math.min(...stills.flatMap(a => a.tracks.map(t => t.times[0]))); let poseOn = false;
function setPose(n) { if (!poseOn) { mixer.stopAllAction(); stills.forEach(a => poseMixer.clipAction(a).play()); poseOn = true; } poseMixer.setTime(start + meta.poses.indexOf(n) / meta.fps + 1e-4); model.updateMatrixWorld(true); dirty = true; }
const acts = {}; for (const a of gltf.animations) if (clipOf[a.name]) { const c = acts[a.name] = mixer.clipAction(a); if (!clipOf[a.name].loop) { c.setLoop(THREE.LoopOnce); c.clampWhenFinished = true; } }
// ---- how one movement leads to another. A change of gait is its own clip: it starts at a fixed moment of the first gait and ends at a fixed moment of the second, so no foot slips.
// Clips that start or end standing, sitting or lying take up what is left of the pose before them over a third of a second (`Pose`).
const ROUTE = { idle: { walk: 'idle_walk', sit_idle: 'sit', lie_idle: 'lie' }, walk: { idle: 'walk_idle', trot: 'walk_trot', stalk: 'walk_stalk' }, stalk: { walk: 'stalk_walk', gallop: 'stalk_gallop' }, trot: { walk: 'trot_walk', gallop: 'trot_gallop' }, gallop: { trot: 'gallop_trot' }, sit_idle: { idle: 'up_sit' }, lie_idle: { idle: 'up_lie' } };
const NEXT = { sit: 'sit_idle', lie: 'lie_idle', up_sit: 'idle', up_lie: 'idle' }, HOME = { sit: 'sit_idle', lie: 'lie_idle' }, STILL = { idle: 'stand', sit_idle: 'sit', lie_idle: 'lie' }, ACT = { sit: 'sit', up_sit: 'sit', lie: 'lie', up_lie: 'lie', gallop: 'run', trot_gallop: 'run', stalk_gallop: 'run', gallop_trot: 'run', stalk: 'hunt', walk_stalk: 'hunt' }, gait = n => (clipOf[n] || {}).speed > 0;
let now = null, goal = null, rate = 1, prevT = 0, warm = 1;                                  // warm: seconds since the animal began to move from rest
function step(from, to) {                                   // first move of the shortest way from one movement to another
  const seen = { [from]: null }, q = [from]; while (q.length) { const n = q.shift(); if (n === to) { let k = n; while (seen[k] !== from) k = seen[k]; return k; } for (const m in ROUTE[n] || {}) if (!(m in seen) && (acts[ROUTE[n][m] || m])) { seen[m] = n; q.push(m); } } return null; }
function start_(n, melt, at) {                              // melt 0: cut to an identical pose at time `at`; otherwise the seconds in which the rest of the old pose goes
  if (poseOn) { poseMixer.stopAllAction(); poseOn = false; } const a = acts[n]; if (!a || n === now) return; pose.restore(); const shift = now && clipOf[now].shift || 0; if (melt && now) pose.before(); else pose.clear();
  mixer.stopAllAction(); if (melt && STILL[now] && !STILL[n]) warm = 0; if (n === 'idle_walk') steer.loosen(); a.reset(); a.time = at || 0; a.setEffectiveWeight(1).play(); mixer.update(0);                     // stopping the old clip puts the bones back to the neutral pose: take the new clip's pose at once, or that pose is drawn for one frame
  if (melt && now) pose.after(melt, shift); now = n; prevT = a.time; onclip(goal && goal !== n ? goal : n);
}
function play(n) { if (n === 'look') { life.scan = life.t + 11; life.nextGaze = life.t; if (!STILL[now]) n = 'idle'; else { goal = null; onclip(now); need = true; return; } } else life.scan = 0; if (!acts[n]) return; goal = HOME[n] || n; if (!now) start_(n, 0); onclip(goal); need = true; }
let onclip = () => {};
// How far a clip carries the body between two of its moments. The speed is a line between its samples, so its sum is taken exactly: "speed times frame time" makes the feet slide whenever the animal speeds up or slows down
for (const n in clipOf) { const c = clipOf[n]; if (!c.v) continue; const h = c.T / (c.v.length - 1); c.way = [0]; for (let i = 1; i < c.v.length; i++) c.way.push(c.way[i - 1] + (c.v[i - 1] + c.v[i]) / 2 * h); }
const way = (c, t) => { const n = c.v.length - 1, x = Math.min(n, Math.max(0, t / c.T * n)), i = Math.min(n - 1, Math.floor(x)), f = x - i; return c.way[i] + (c.v[i] * f + (c.v[i + 1] - c.v[i]) * f * f / 2) * c.T / n; }, gone = (n, t, h) => { const c = clipOf[n]; return c.v ? way(c, t + h) - way(c, t) : c.speed * h; };
function advance(dt) { ease(dt); if (!(dt > 0)) return;
  dt *= rate; if (brain) brain.update(dt); warm += dt; const u = Math.min(1, warm / .35), h = dt * (brain ? brain.pace : 1) * (.12 + .88 * u * u * (3 - 2 * u)), a0 = acts[now], t0 = a0 ? a0.time : 0; pose.restore(); mixer.update(h); clock += dt; let m = a0 ? gone(now, t0, h) : 0;
  const a = acts[now], c = clipOf[now]; if (a) {
    const d = a.getClip().duration, t = a.time;
    if (c.to) { if (t >= d - 1e-4) { const [to, at] = c.to, over = Math.max(0, t0 + h - d); start_(to, 0, (at + over) % clipOf[to].T); m += gone(to, at, over); } }                                     // a change of gait has ended
    else if (NEXT[now] && !c.loop) { if (t >= d - 1e-4) start_(NEXT[now], c.shift ? .6 : .35, Math.max(0, t0 + h - d)); }
    else if (goal && goal !== now) {
      const to = step(now, goal), k = to && ROUTE[now][to]; if (!to) goal = null;
      else if (clipOf[k].from && gait(now)) { const f = clipOf[k].from[1], q = t >= prevT ? f >= prevT && f <= t : f >= prevT || f <= t; if (q) { const over = (t - f + d) % d; m += gone(k, 0, over) - clipOf[now].speed * over; start_(k, 0, over); } }      // wait for the moment the change starts from
      else start_(k, .35);
    }
    if (goal === now) goal = null; prevT = acts[now].time;
  }
  const slip = pose.step(h); m += slip; if (camera) camera.slip += slip; pose.keep(); pose.lay(pose.k); steer.go(m, dt); steer.live(dt); if (now) life.update(dt, ACT[now] || STILL[now] || 'walk', Math.max(0, steer.speed), now === 'gallop' ? (brain ? brain.pace : 1) / .38 : 0); life.apply();
  model.updateMatrixWorld(true); dirty = true;
}
// ---- place in the world. The animal stays at the origin of the drawing and turns there; the plain moves past it
const place = { x: 0, y: 0, heading: 0 }; let clock = 0; const steer = new Steer(bones.bones, place), pose = new Pose(skin, 'pelvis'), life = new Life(THREE, skin, steer, meta.lids || { axis: [-.463, .873, .152], turn: [40, 14.4] });
const boneAt = n => skin.skeleton.bones.findIndex(b => b.name === n), PAWS = ['ftoe1L ftoe2L', 'ftoe1R ftoe2R', 'htoe1L htoe2L', 'htoe1R htoe2R'].map(s => { const i = s.split(' ').map(boneAt), v = new THREE.Vector3(); return { i, rest: i.reduce((z, k) => z + v.setFromMatrixPosition(new THREE.Matrix4().copy(skin.skeleton.boneInverses[k]).invert()).y / i.length, 0) }; }), HIPS = ['femL', 'femR'].map(boneAt), CHEST = ['armL', 'armR'].map(boneAt);
const mid = (o, list) => { o.set(0, 0, 0); for (const k of list) { const e = skin.skeleton.bones[k].matrixWorld.elements; o.x += e[12] / list.length; o.y += e[13] / list.length; o.z += e[14] / list.length; } return o; };
function touch() { PAWS.forEach((p, k) => { mid(U.uFeet.value[k], p.i).z -= p.rest; }); mid(U.uHip.value, HIPS); mid(U.uChest.value, CHEST); }      // where paws and body are, for the grass and the shade on the ground
let setting = null, brain = null, camera = null; function openSetting() { setting = new Savanna(renderer, q.grass); scene.add(setting.group); brain = new Brain({ play, clip: () => now, steer, life, place, land: new Land(setting.trees, setting.far.geometry.attributes.iTree.array, MOUND) }); camera = new Camera({ ctl, cam: persp, place, steer, land: brain.land, top: topAt }); return setting; }
// test poses straight from the Python rig: one 4x4 (row-major, z-up, relative to rest) per bone, plus corrective weights
function setSkin(s) { const sk = skin.skeleton, m = new THREE.Matrix4(), rr = root.matrixWorld; scene.matrixWorldAutoUpdate = false; sk.bones.forEach((b, i) => { const a = s.M[b.name]; b.matrixWorld.copy(sk.boneInverses[i]).invert().premultiply(rr).premultiply(m.set(...a)); }); const d = skin.morphTargetDictionary; for (const k in d) skin.morphTargetInfluences[d[k]] = s.ks[k] || 0; dirty = true; }
// the 4096 coat map is needed once, to colour the hairs; the skin under the fur then keeps a 2048 copy (22 MB on the GPU instead of 89)
let coatSmall = null; const again = { ...fur.again, shadow: 0, hair: 0, grass: 0 }; fur.again = again; function shrinkCoat() { const c = document.createElement('canvas'); c.width = c.height = 2048; const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(coat.image, 0, 0, 2048, 2048); coatSmall = new THREE.CanvasTexture(c); coatSmall.flipY = false; coatSmall.anisotropy = 8; coatSmall.colorSpace = coat.colorSpace; matSkin.uniforms.coat.value = fur.matH.uniforms.coat.value = coatSmall; coat.dispose(); }
let dirty = true, W, H, stats = {}; const js = { animation: 0, passes: 0, detail: 0, draw: 0 }; const c0 = new THREE.Vector3(), n0 = new THREE.Vector3(), fr = new THREE.Frustum(), pm = new THREE.Matrix4(), sp = new THREE.Sphere();
let pr = null; const pv = [];                               // patch centres on the CPU: rest pose moved by the main bone of the patch, good enough for detail levels
for (const p of fur.patches) { const g = skin.geometry, v = p.vid, si = g.attributes.skinIndex, sw = g.attributes.skinWeight; let b = 0; for (let k = 1; k < 4; k++) if (sw.getComponent(v, k) > sw.getComponent(v, b)) b = k; pv.push({ bone: si.getComponent(v, b), p: new THREE.Vector3().fromBufferAttribute(g.attributes.position, v), n: new THREE.Vector3().fromBufferAttribute(g.attributes.normal, v), w: new THREE.Vector3(), wn: new THREE.Vector3() }); }
function movePatches() { const m = new THREE.Matrix4(); for (const p of pv) { m.multiplyMatrices(skin.skeleton.bones[p.bone].matrixWorld, skin.skeleton.boneInverses[p.bone]).multiply(skin.bindMatrix); p.w.copy(p.p).applyMatrix4(m); p.wn.copy(p.n).transformDirection(m); } }
// ---- one frame: first the passes that pose the body, then the choice of hairs for this view, the table of those hairs, and the picture
matSkin.uniforms.uPos.value = fur.V.textures[0]; matSkin.uniforms.uNrm.value = fur.N.textures[0]; const alone = new THREE.Scene(); alone.matrixWorldAutoUpdate = false; const extra = (list, n) => { alone.children = list; for (let i = 0; i < n; i++) renderer.render(alone, cam); };
function passes() {
  if (!dirty) { js.passes = 0; return; } const t0 = performance.now(); renderer.info.reset(); if (scene.matrixWorldAutoUpdate) { scene.updateMatrixWorld(); if (!tool || params.has('turn')) steer.bend(); } touch(); sendBones(); fur.pose(skin.matrixWorld); shadowPass(1 + again.shadow); movePatches(); dirty = false; if (!coatSmall) shrinkCoat(); js.passes = performance.now() - t0;
}
function picture() {
  const t1 = performance.now();
  cam.updateMatrixWorld(); U.uCam.value.setFromMatrixPosition(cam.matrixWorld); cam.getWorldDirection(U.uViewDir.value).negate(); U.uOrtho.value = cam.isOrthographicCamera ? 1 : 0; U.uPx.value = cam.isOrthographicCamera ? (cam.top - cam.bottom) / cam.zoom / H : 2 * Math.tan(cam.fov * Math.PI / 360) / H;
  fr.setFromProjectionMatrix(pm.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)); fur.patches.forEach((p, i) => p.m = pv[i]); const E = U.uCam.value, D = U.uViewDir.value;
  if (q.layers > 0) fur.lod(p => U.uOrtho.value ? U.uPx.value : U.uPx.value * Math.max(.03, c0.subVectors(E, p.m.w).dot(D)), p => { sp.center.copy(p.m.w); sp.radius = .07; if (!fr.intersectsSphere(sp)) return -1; const v = U.uOrtho.value ? D : n0.subVectors(E, p.m.w).normalize(); return p.m.wn.dot(v) + (params.has('nocull') ? 9 : .72); }); else { fur.drawn = 0; fur.geo.instanceCount = 0; }
  const t2 = performance.now(); fur.strands(); const t3 = performance.now(); if (setting) setting.update(clock, place, cam); renderer.setRenderTarget(null); renderer.clear(); renderer.render(scene, cam);
  if (again.hair + again.grass) { renderer.autoClear = false; extra([fur.mesh], again.hair); if (setting) extra(setting.parts.grass, again.grass); renderer.autoClear = true; } js.detail = t2 - t1; js.passes += t3 - t2; js.draw = performance.now() - t3; stats = { calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, hairs: fur.drawn, computed: fur.computed, table: fur.count, shells: fur.shellGeo.instanceCount, buildMs: Math.round(fur.buildMs), textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries, mem: fur.memoryMB(), skinTris: skin.geometry.index.count / 3, skinVerts: fur.nv, patches: fur.patches.length, q };
}
function draw() { passes(); picture(); }
function size(w, h, dpr) { W = w; H = h; renderer.setPixelRatio(dpr); renderer.setSize(w, h, false); H = h * dpr; }
const ctl = new OrbitControls(persp, canvas); ctl.target.set(-.02, 0, .45); ctl.minDistance = .4; ctl.maxDistance = 12; ctl.addEventListener('change', () => need = true); let need = true, live = true;
// ---- another quality while the page runs: pixels and shadow map at once, hairs and grass within a few seconds so nothing jumps
let hairsTo = null, much = 1, drawnGrass = q.grass; function setQuality(s, now) { const soft = !now && fur.drawn; q.dpr = s.dpr; if (s.shadow !== q.shadow) { q.shadow = s.shadow; sunMap.setSize(s.shadow, s.shadow); dirty = true; } hairsTo = { maxDraw: s.maxDraw, layers: s.layers, grass: s.grass }; if (!soft) ease(1e9); }
function setGrass(f) { much = f; if (setting) setting.setGrass(q.grass * much); }      // f: 0 none, 1 what goes with the quality
function ease(dt) { if (!hairsTo) return; const o = fur.opt, near = (a, b, d) => Math.abs(b - a) <= d ? b : a + Math.sign(b - a) * d; q.maxDraw = o.maxDraw = near(o.maxDraw, hairsTo.maxDraw, 45000 * dt); q.layers = o.layers = near(o.layers, hairsTo.layers, .5 * dt); q.grass = near(q.grass, hairsTo.grass, .15 * dt); if (setting && (Math.abs(q.grass - drawnGrass) > .04 || q.grass === hairsTo.grass)) { drawnGrass = q.grass; setting.setGrass(q.grass * much); } if (o.maxDraw === hairsTo.maxDraw && o.layers === hairsTo.layers && q.grass === hairsTo.grass) hairsTo = null; }
const MOST = 4.2e6, fit = () => { const w = innerWidth, h = innerHeight; size(w, h, Math.min(devicePixelRatio, q.dpr, Math.sqrt(MOST / w / h))); persp.aspect = w / h; persp.near = .1; persp.far = 1600; persp.updateProjectionMatrix(); need = true; };
// same light description as the Cycles jobs
function setLight(L, R) { const v = k => new THREE.Vector3(...k), f = (k, o) => o.copy(R ? new THREE.Vector3().addScaledVector(R[0], k[0]).addScaledVector(R[1], k[1]).addScaledVector(R[2], k[2]) : v(k)).normalize(); f(L.keydir || [.3, .4, .85], U.uSunDir.value); U.uSunCol.value.setRGB(...(L.keycol || [1, .93, .82])).multiplyScalar(L.key ?? 3); U.uSky.value.setRGB(...(L.skycol || [.62, .72, .86])).multiplyScalar(L.sky ?? .8); U.uGround.value.setRGB(...(L.ground || [.2, .17, .11])).multiplyScalar(L.sky ?? .8); f(L.filldir || [.9, .1, .6], U.uFillDir.value); U.uFillCol.value.setRGB(...(L.fillcol || [.8, .88, 1])).multiplyScalar(L.fill ?? .3); U.uContrast.value = L.contrast ?? 1; U.uShadowOn.value = (L.soft ?? .02) > .3 ? 0 : 1; dirty = true; }
window.CH = { verts() { const n = fur.V.width * fur.V.height * 4, a = new Float32Array(n); renderer.readRenderTargetPixels(fur.V, 0, 0, fur.V.width, fur.V.height, a, undefined, 0); return Array.from(a.subarray(0, fur.nv * 4)); }, THREE, U, fur, q, meta, setPose, setLight, matSkin, play, acts, mixer, js, again, setQuality, advance, passes, picture, halt() { live = false; if (brain) brain.stop(); }, brain: () => brain, camera: () => camera, place, steer, life, pose, setting: () => setting, seek(n, t) { if (brain) brain.stop(); pose.restore(); mixer.stopAllAction(); now = null; start_(n, 0); acts[n].time = t; mixer.update(0); model.updateMatrixWorld(true); scene.matrixWorldAutoUpdate = true; dirty = true; draw(); }, stats: () => stats, renderer, persp, ctl,
  shot(j) {                                                 // j: a Cycles job {pose name, cam, light, w, h}
    live = false; if (setting) setting.group.visible = false; renderer.setClearColor(0, 0); size(j.w, j.h, j.dpr || 1); const c = j.cam, loc = new THREE.Vector3(...c.loc), tg = new THREE.Vector3(...c.target); let X, Y, Z; if (c.R) { X = new THREE.Vector3(c.R[0][0], c.R[1][0], c.R[2][0]); Y = new THREE.Vector3(c.R[0][1], c.R[1][1], c.R[2][1]); Z = new THREE.Vector3(c.R[0][2], c.R[1][2], c.R[2][2]); } else { Z = loc.clone().sub(tg).normalize(); X = new THREE.Vector3(0, 0, 1).cross(Z); if (X.length() < .05) X.set(0, 1, 0); X.normalize(); Y = Z.clone().cross(X); }
    if (c.ortho) { cam = ortho; const s = c.ortho / Math.max(j.w, j.h) / 2, a = j.w * s, b = j.h * s; Object.assign(ortho, { left: -a, right: a, top: b, bottom: -b, near: .01, far: 60, zoom: 1 }); if (c.sx || c.sy) { const k = c.ortho; ortho.left += (c.sx || 0) * k; ortho.right += (c.sx || 0) * k; ortho.top += (c.sy || 0) * k; ortho.bottom += (c.sy || 0) * k; } } else { cam = persp; persp.aspect = j.w / j.h; persp.fov = 2 * Math.atan(36 / 2 / c.lens * (j.w >= j.h ? j.h / j.w : 1)) * 180 / Math.PI; if (c.sx || c.sy) persp.setViewOffset(j.w, j.h, (c.sx || 0) * Math.max(j.w, j.h), -(c.sy || 0) * Math.max(j.w, j.h), j.w, j.h); else persp.clearViewOffset(); }
    if (cam === persp) { const D = loc.distanceTo(tg); persp.near = Math.max(.01, D - 3); persp.far = D + 3; } cam.matrixAutoUpdate = false; if (c.roll) { const a = c.roll * Math.PI / 180; const x2 = X.clone().multiplyScalar(Math.cos(a)).addScaledVector(Y, Math.sin(a)); Y = Y.multiplyScalar(Math.cos(a)).addScaledVector(X, -Math.sin(a)); X = x2; } cam.matrix.makeBasis(X, Y, Z).setPosition(loc); cam.matrixWorldNeedsUpdate = true; cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
    const vd = loc.clone().sub(tg).normalize(), rt = new THREE.Vector3(0, 0, 1).cross(vd); if (rt.length() < .05) rt.set(0, 1, 0); rt.normalize(); setLight(j.light || {}, [rt, vd.clone().cross(rt), vd]); scene.matrixWorldAutoUpdate = true; if (j.skin) setSkin(j.skin); else setPose(j.poseName || 'rest'); draw(); return canvas.toDataURL('image/png'); } };
if (!tool) (await import('./page.js')).page({ params, q, meta, acts, play, advance, passes, picture, draw, fit, setLight, ctl, persp, openSetting, place, renderer, fur, js, again, wish, setQuality, setGrass, status, stats: () => stats, brain: () => brain, camera: () => camera, setRate(r) { rate = r; }, onClip(f) { onclip = f; }, redraw: () => need, clear: () => { need = false; }, live: () => live });
status.textContent = ''; window.READY = true;

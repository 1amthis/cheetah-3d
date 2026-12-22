// Light model shared by fur, skin, eyes and hard parts, so nothing looks lit by a different sun. World is z-up, metres.
import * as THREE from 'three';
export const U = {
  uSunDir: { value: new THREE.Vector3(.3, .4, .85).normalize() }, uSunCol: { value: new THREE.Color(1, .93, .82) },
  uSky: { value: new THREE.Color(.5, .58, .7) }, uGround: { value: new THREE.Color(.2, .17, .11) },
  uFillDir: { value: new THREE.Vector3(0, 0, 1) }, uFillCol: { value: new THREE.Color(0, 0, 0) },
  uShadow: { value: null }, uShadowM: { value: new THREE.Matrix4() }, uShadowOn: { value: 1 }, uContrast: { value: 1 }, uExposure: { value: 1 },
  uOrtho: { value: 0 }, uViewDir: { value: new THREE.Vector3() }, uCam: { value: new THREE.Vector3() }, uPx: { value: .001 }, // metres per pixel at one metre (or everywhere if orthographic)
};
export const LIGHT = /* glsl */`
uniform vec3 uSunDir,uSunCol,uSky,uGround,uFillDir,uFillCol; uniform highp sampler2D uShadow; uniform mat4 uShadowM; uniform float uShadowOn,uContrast,uExposure;
vec3 hemi(vec3 n){ return mix(uGround,uSky,.5+.5*n.z); }
float shadow(vec3 p,float bias){
  if(uShadowOn<.5) return 1.; vec4 q=uShadowM*vec4(p,1.); vec3 s=q.xyz*.5+.5; if(s.x<0.||s.y<0.||s.x>1.||s.y>1.) return 1.;
  float o=0.; vec2 e=1.6/vec2(textureSize(uShadow,0));
  for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++) o+=step(s.z-bias,texture(uShadow,s.xy+vec2(i,j)*e).r);
  return o/9.;
}
vec3 encode(vec3 c){   // sRGB, then a camera-like curve: deeper blacks, same mid grey (same curve as the Cycles comparisons)
  c=clamp(c*uExposure,0.,1.); c=mix(c*12.92,1.055*pow(max(c,1e-5),vec3(1./2.4))-.055,step(.0031308,c));
  float p=.42,k=1.+.55*uContrast; vec3 a=p*pow(max(c,1e-4)/p,vec3(k)),b=1.-(1.-p)*pow(max((1.-c)/(1.-p),1e-4),vec3(1.+.25*uContrast)); return mix(a,b,step(p,c));
}
float ggx(vec3 n,vec3 v,vec3 l,float r){ vec3 h=normalize(v+l); float a=r*r,a2=a*a,nh=max(dot(n,h),0.),nl=max(dot(n,l),0.),nv=max(dot(n,v),1e-3); float d=nh*nh*(a2-1.)+1.; float f=.04+.96*pow(1.-max(dot(v,h),0.),5.); float k=a*.5; return f*a2/(3.1416*d*d)*nl/(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k)+1e-4); }
vec3 envSky(vec3 r){ return mix(uGround*.8,uSky*1.25,smoothstep(-.12,.35,r.z)); }
`;
export const VIEW = /* glsl */`
uniform float uOrtho,uPx; uniform vec3 uViewDir,uCam;
vec3 viewVec(vec3 p){ return uOrtho>.5?uViewDir:normalize(uCam-p); }
float pxSize(vec3 p){ return uOrtho>.5?uPx:uPx*max(dot(uCam-p,uViewDir),.02); }
`;

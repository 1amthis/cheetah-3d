import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import os
"""Cycles renders with real hair curves. cyc.py jobs.json [k n]
job: pose (dict), cam (as in render2), w,h,samples,out, hair (count) or 0, light {key dir (right,up,toward),key,sky,skycol,keycol,fill}, bg [r,g,b] or null (transparent), region {'c':[x,y,z],'r':m} optional, rad mm"""
import bpy,json,sys,math,time,numpy as np
from mathutils import Vector,Matrix
from groom import *
def mat(nm): m=bpy.data.materials.new(nm); m.use_nodes=True; return m,m.node_tree,m.node_tree.nodes['Principled BSDF']
def setf(p,**k):
    for a,b in k.items(): p.inputs[a.replace('_',' ')].default_value=b
def meshobj(s,nm,V,F,m,uv=None,mi=None):
    me=bpy.data.meshes.new(nm); me.from_pydata(np.asarray(V,float).tolist(),[],np.asarray(F).tolist()); me.polygons.foreach_set('use_smooth',[True]*len(F)); o=bpy.data.objects.new(nm,me); s.collection.objects.link(o)
    for a in(m if isinstance(m,list) else [m]): me.materials.append(a)
    if mi is not None: me.polygons.foreach_set('material_index',np.asarray(mi,np.int32))
    if uv is not None: l=me.uv_layers.new(name='uv'); l.data.foreach_set('uv',np.asarray(uv,np.float32).reshape(-1))
    return o
def curvesobj(s,nm,C,rad,cols,m,taper=(1.,.15)):
    n,k=C.shape[:2]; cu=bpy.data.hair_curves.new(nm); cu.add_curves([k]*n); cu.set_types(type='CATMULL_ROM'); cu.attributes['position'].data.foreach_set('vector',C.reshape(-1).astype(np.float32)); t=np.linspace(0,1,k); tp=np.interp(t,[0,.55,1],[taper[0],taper[0]*.92,taper[1]]); r=cu.attributes.get('radius') or cu.attributes.new('radius','FLOAT','POINT'); r.data.foreach_set('value',(rad[:,None]*tp[None]).reshape(-1).astype(np.float32))
    for a,c in cols.items(): x=cu.attributes.new(a,'FLOAT_COLOR','CURVE'); x.data.foreach_set('color',np.c_[c,np.ones(n)].astype(np.float32).reshape(-1))
    cu.materials.append(m); o=bpy.data.objects.new(nm,cu); s.collection.objects.link(o); return o
IOR=[float(q) for q in os.environ.get('HAIR_IOR','1.18,1.42').split(',')]
def hairmat(nm,rough=.34,rad=.45,coat=0.,attr=True,col=(1,1,1),gain=1.):
    m=bpy.data.materials.new(nm); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); out=nt.nodes.new('ShaderNodeOutputMaterial'); h=nt.nodes.new('ShaderNodeBsdfHairPrincipled'); h.model='CHIANG'; h.parametrization='COLOR'; h.inputs['Roughness'].default_value=rough; h.inputs['Radial Roughness'].default_value=rad; h.inputs['Coat'].default_value=coat; h.inputs['IOR'].default_value=1.47; h.inputs['Random Roughness'].default_value=.25; nt.links.new(h.outputs[0],out.inputs[0])
    if attr:
        a=nt.nodes.new('ShaderNodeAttribute'); a.attribute_name='root'; b=nt.nodes.new('ShaderNodeAttribute'); b.attribute_name='tip'; hi=nt.nodes.new('ShaderNodeHairInfo'); mx=nt.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; rm=nt.nodes.new('ShaderNodeMapRange'); rm.inputs[1].default_value=.45; rm.inputs[2].default_value=.95; a0=nt.nodes.new('ShaderNodeAttribute'); a0.attribute_name='base'; m0=nt.nodes.new('ShaderNodeMix'); m0.data_type='RGBA'; r0=nt.nodes.new('ShaderNodeMapRange'); r0.inputs[1].default_value=.0; r0.inputs[2].default_value=.45; nt.links.new(hi.outputs['Intercept'],r0.inputs[0]); nt.links.new(r0.outputs[0],m0.inputs[0]); nt.links.new(a0.outputs['Color'],m0.inputs[6]); nt.links.new(a.outputs['Color'],m0.inputs[7]); nt.links.new(hi.outputs['Intercept'],rm.inputs[0]); nt.links.new(rm.outputs[0],mx.inputs[0]); nt.links.new(m0.outputs[2],mx.inputs[6]); nt.links.new(b.outputs['Color'],mx.inputs[7]); nt.links.new(mx.outputs[2],h.inputs['Color'])
    if attr:   # dark hairs lose most of their surface sheen, or spots go grey when the camera looks along the hair (n501)
        bw=nt.nodes.new('ShaderNodeRGBToBW'); mr=nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value=.03; mr.inputs[2].default_value=.16; mr.inputs[3].default_value=IOR[0]; mr.inputs[4].default_value=IOR[1]; nt.links.new(m0.outputs[2],bw.inputs[0]); nt.links.new(bw.outputs[0],mr.inputs[0]); nt.links.new(mr.outputs[0],h.inputs['IOR'])
    if not attr: h.inputs['Color'].default_value=(*col,1)
    return m
def image(nm,arr):
    h,w=arr.shape[:2]; i=bpy.data.images.new(nm,w,h,alpha=False,float_buffer=True); i.colorspace_settings.name='Non-Color'; a=np.ones((h,w,4),np.float32); a[...,:3]=arr[::-1,:,:3]; i.pixels.foreach_set(a.reshape(-1)); i.update(); return i
def skinmats(body):
    m,nt,p=mat('skin'); t=nt.nodes.new('ShaderNodeTexImage'); t.image=body['img']; mul=nt.nodes.new('ShaderNodeMix'); mul.data_type='RGBA'; mul.blend_type='MULTIPLY'; mul.inputs[0].default_value=1; g=body['under']; mul.inputs[7].default_value=(g,g*.93,g*.88,1); al=nt.nodes.new('ShaderNodeTexImage'); al.image=body['fur']; m2=nt.nodes.new('ShaderNodeMix'); m2.data_type='RGBA'; nt.links.new(t.outputs[0],mul.inputs[6]); nt.links.new(al.outputs[0],m2.inputs[0]); nt.links.new(t.outputs[0],m2.inputs[6]); nt.links.new(mul.outputs[2],m2.inputs[7]); nt.links.new(m2.outputs[2],p.inputs['Base Color'])
    r=nt.nodes.new('ShaderNodeMapRange'); r.inputs[3].default_value=.24; r.inputs[4].default_value=.85; nt.links.new(al.outputs[0],r.inputs[0]); nt.links.new(r.outputs[0],p.inputs['Roughness'])
    # pebbled leather on the bare skin
    v=nt.nodes.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value=1250; tc=nt.nodes.new('ShaderNodeTexCoord'); nt.links.new(tc.outputs['Object'],v.inputs['Vector']); bp=nt.nodes.new('ShaderNodeBump'); bp.invert=True; bp.inputs['Strength'].default_value=.6; bp.inputs['Distance'].default_value=.00035; nt.links.new(v.outputs['Distance'],bp.inputs['Height']); nt.links.new(bp.outputs[0],p.inputs['Normal'])
    # thin ears let light through
    at=nt.nodes.new('ShaderNodeAttribute'); at.attribute_name='thin'; tl=nt.nodes.new('ShaderNodeBsdfTranslucent'); nt.links.new(t.outputs[0],tl.inputs[0]); ms_=nt.nodes.new('ShaderNodeMixShader'); nt.links.new(at.outputs['Fac'],ms_.inputs[0]); nt.links.new(p.outputs[0],ms_.inputs[1]); nt.links.new(tl.outputs[0],ms_.inputs[2]); nt.links.new(ms_.outputs[0],nt.nodes['Material Output'].inputs[0])
    ms=[m]
    for nm,c,ro in(('eye',(.02,.015,.01),.1),('lips',(.018,.014,.014),.28),('teeth',(.74,.66,.50),.28),('mouth',(.12,.040,.038),.35),('mark',(.8,.1,.05),.6),('iris',(.3,.13,.04),.1),('claw',(.30,.24,.17),.32)): a,_,q=mat(nm); q.inputs['Base Color'].default_value=(*c,1); q.inputs['Roughness'].default_value=ro; ms.append(a)
    return ms
def eyetex(n=768):
    """iris painted by rule: grey-tan outer zone, amber star around the pupil, dark limbus (n614, o207)"""
    y,x=np.mgrid[:n,:n]; x=(x+.5)/n*2-1; y=1-(y+.5)/n*2; r=np.hypot(x,y)*2; a=np.arctan2(y,x); R=np.random.RandomState(2); q=np.linspace(-np.pi,np.pi,2049)[:-1]
    def fib(k,s): v=gaussian_filter(R.randn(2048),k,mode='wrap'); return np.interp(a,q,v/v.std())*s
    f1,f2,f3=fib(3,1),fib(9,1),fib(40,1); star=.47+.07*f3+.035*f2; w=np.clip((star-r)/.16+.5,0,1); amber=np.array([132,84,46.]); inner=np.array([108,64,34.]); outer=np.array([130,98,68.]); c=outer+(amber-outer)*w[...,None]; c=c+(inner-c)*(np.clip((.30-r)/.12,0,1)*.6)[...,None]; c=c*(1+.028*(f1*np.clip(r*1.6,.2,1)))[...,None]*(1+.05*f2)[...,None]; mott=gaussian_filter(R.randn(n,n),7); c=c*(1+.05*mott/mott.std())[...,None]
    c=c*(1-.80*np.clip((y*2+.05)/.62,0,1)**.8)[...,None]          # lash and lid shadow on the upper half (o207, n614)
    lim=np.clip((r-.70)/.26,0,1)**1.5; c=c*(1-lim[...,None])+np.array([22,14,10.])*lim[...,None]; pu=np.clip((.245+.006*f2-r)/.055+.5,0,1); pu=pu*pu*(3-2*pu); c=c*(1-pu[...,None])+np.array([3,3,4.])*pu[...,None]; c[r>1.0]=np.array([20,14,11]); return np.clip(c/255,0,1).astype(np.float32)
_g={}
def render(j):
    t0=time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; cy=s.cycles; cy.device='CPU'; cy.use_denoising=bool(j.get('denoise',0)); s.render.threads_mode='FIXED'; s.render.threads=j.get('threads',4); cy.samples=j.get('samples',48); cy.max_bounces=8; cy.transparent_max_bounces=16; cy.use_adaptive_sampling=True; cy.adaptive_threshold=.03; s.view_settings.view_transform=j.get('view','Standard'); s.view_settings.exposure=j.get('exposure',0.); s.view_settings.look=j.get('look','None'); s.cycles_curves.shape='RIBBONS' if j.get('ribbon',1) else 'THICK'; s.cycles.filter_width=1.2
    L=j.get('light',{}); w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; nt=w.node_tree; b=nt.nodes['Background']
    # sky above, ground bounce below
    tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); rp=nt.nodes.new('ShaderNodeValToRGB'); mr=nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value=-1; nt.links.new(tc.outputs['Generated'],sp.inputs[0]); nt.links.new(sp.outputs[2],mr.inputs[0]); nt.links.new(mr.outputs[0],rp.inputs[0]); e=rp.color_ramp.elements; e[0].position=.42; e[0].color=(*L.get('ground',(.20,.17,.11)),1); e[1].position=.62; e[1].color=(*L.get('skycol',(.62,.72,.86)),1); 
    r2=nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(mr.outputs[0],r2.inputs[0]); e2=r2.color_ramp.elements; g_=L.get('ground',(.20,.17,.11)); e2[0].position=.50; e2[0].color=(*[.35*q for q in g_],1); e2[1].position=.70; e2[1].color=(*[1.5*q for q in L.get('skycol',(.62,.72,.86))],1); x2=e2.new(.60); x2.color=(*[.30*q for q in g_],1); lp=nt.nodes.new('ShaderNodeLightPath'); mg=nt.nodes.new('ShaderNodeMix'); mg.data_type='RGBA'; nt.links.new(lp.outputs['Is Singular Ray'],mg.inputs[0]); nt.links.new(rp.outputs[0],mg.inputs[6]); nt.links.new(r2.outputs[0],mg.inputs[7]); nt.links.new(mg.outputs[2],b.inputs[0]); b.inputs[1].default_value=L.get('sky',.8)
    c=j['cam']; loc=Vector(c['loc']); tg=Vector(c['target']); vd=(loc-tg).normalized(); up=Vector((0,0,1)); rt=up.cross(vd); rt=rt.normalized() if rt.length>.05 else Vector((0,1,0)); uu=vd.cross(rt)
    for k,en,ang,col in((L.get('keydir',(-.5,.8,.5)),L.get('key',3.),L.get('soft',.02),L.get('keycol',(1,.93,.82))),(L.get('filldir',(.9,.1,.6)),L.get('fill',.3),.8,L.get('fillcol',(.8,.88,1)))):
        l=bpy.data.lights.new('sun','SUN'); l.energy=en; l.angle=ang; l.color=col; o=bpy.data.objects.new('sun',l); o.rotation_euler=(rt*k[0]+uu*k[1]+vd*k[2]).to_track_quat('Z','Y').to_euler(); s.collection.objects.link(o)
    po=posed(j.get('pose')); im=tex(j.get('tex',4096)); rs=im if im.shape[0]<=2048 else im[::2,::2]; hair=j.get('hair',0); body=dict(img=image('coat',rs),fur=image('fur',np.repeat(rs[...,3:],3,-1)),under=.55 if hair else 1.); ms=skinmats(body); sf=np.flatnonzero((F0<NS).all(1)); meshobj(s,'skin',po['skin'] if hair else po['clay'],FS,ms,uv=UVC,mi=MAT[sf]).data.attributes.new('thin','FLOAT','POINT').data.foreach_set('value',.6*np.isin(TAG,['ear','earin']).astype(np.float32)); X,Fp,mp=po['parts']; meshobj(s,'parts',X,Fp,ms,mi=mp)
    ei=image('iris',lin(eyetex())); m,n2,p=mat('irisT'); t=n2.nodes.new('ShaderNodeTexImage'); t.image=ei; n2.links.new(t.outputs[0],p.inputs['Base Color']); p.inputs['Roughness'].default_value=.45; p.inputs['Specular IOR Level'].default_value=0.
    for V,F,uv in po['eyes']: meshobj(s,'eye',V,F,m,uv=uv[F])
    mc=bpy.data.materials.new('cornea'); mc.use_nodes=True; n3=mc.node_tree; n3.nodes.clear(); o3=n3.nodes.new('ShaderNodeOutputMaterial'); g3=n3.nodes.new('ShaderNodeBsdfGlossy'); g3.inputs['Roughness'].default_value=0.; tr=n3.nodes.new('ShaderNodeBsdfTransparent'); fr=n3.nodes.new('ShaderNodeFresnel'); fr.inputs[0].default_value=1.40; mxs=n3.nodes.new('ShaderNodeMixShader'); n3.links.new(fr.outputs[0],mxs.inputs[0]); n3.links.new(tr.outputs[0],mxs.inputs[1]); n3.links.new(g3.outputs[0],mxs.inputs[2]); n3.links.new(mxs.outputs[0],o3.inputs[0])
    for V,F in po['cornea']: meshobj(s,'cornea',V,F,mc)
    if hair:
        v=np.array(vd); eye=np.array(loc); reg=j.get('region'); orth='ortho' in c
        def sel(P_,N_):
            dv=v if orth else (eye-P_)/np.linalg.norm(eye-P_,axis=1,keepdims=True); k=(N_*dv).sum(1)>-.45
            if reg: k&=np.linalg.norm(P_-np.array(reg['c']),axis=1)<reg['r']
            return k
        dens=None
        if reg: ce=po['skin'][FS].mean(1); dens=np.where(np.linalg.norm(ce-np.array(reg['c']),axis=1)<reg['r']+.02,1.,1e-9)
        lf=density(); dens=lf*(1 if dens is None else dens); C,r,a,b_,ex_=strands(po,hair,select=sel,rad=j.get('rad',.05),texsize=j.get('tex',4096),clump=j.get('clump',.55),dens=dens); print('hairs',len(C),round(time.time()-t0,1),'s',flush=True); curvesobj(s,'fur',C,r,dict(base=ex_['base'],root=a,tip=b_),hairmat('fur',coat=.0))
        wm=hairmat('wh',rough=.2,attr=False,col=(.93,.90,.84))
        for k_ in sorted({len(q) for q,_ in po['whiskers']}): W_=[w_ for w_ in po['whiskers'] if len(w_[0])==k_]; curvesobj(s,'whisk%d'%k_,np.array([q for q,_ in W_]),np.array([q for _,q in W_]),{},wm,taper=(1.,.12))
    if j.get('ground') is not None: q=30; gm,_,gp=mat('gr'); gp.inputs['Base Color'].default_value=(*j.get('groundcol',(.22,.19,.11)),1); gp.inputs['Roughness'].default_value=1; z_=j['ground']; meshobj(s,'g',[(-q,-q,z_),(q,-q,z_),(q,q,z_),(-q,q,z_)],[(0,1,2,3)],gm)
    # the big soft lamps must not mirror in the cornea (they turned the pupils grey); it gets one small catch light
    lit=bpy.data.collections.new('lit'); cor=bpy.data.collections.new('cor'); [ (cor if o_.name.startswith('cornea') else lit).objects.link(o_) for o_ in list(s.collection.objects) if o_.type!='LIGHT']
    for o_ in s.collection.objects:
        if o_.type=='LIGHT': o_.light_linking.receiver_collection=lit
    k=L.get('keydir',(-.5,.8,.5)); l=bpy.data.lights.new('catch','SUN'); l.energy=L.get('catch',.05); l.angle=.05; o=bpy.data.objects.new('catch',l); o.rotation_euler=(rt*k[0]*.5+uu*.75+vd*1.).to_track_quat('Z','Y').to_euler(); s.collection.objects.link(o); o.light_linking.receiver_collection=cor
    cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; cd.clip_start=.01; cd.clip_end=500; co.location=loc; co.rotation_euler=(tg-loc).to_track_quat('-Z','Y').to_euler()
    if 'R' in c: co.matrix_world=Matrix.Translation(c['loc'])@Matrix([list(r_) for r_ in c['R']]).to_4x4()
    if 'roll' in c: co.rotation_euler.rotate_axis('Z',math.radians(c['roll']))
    if 'ortho' in c: cd.type='ORTHO'; cd.ortho_scale=c['ortho']
    else: cd.lens=c['lens']
    cd.shift_x=c.get('sx',0); cd.shift_y=c.get('sy',0); s.render.resolution_x=j['w']; s.render.resolution_y=j['h']; s.render.filepath=j['out']; s.render.image_settings.file_format='PNG'; s.render.film_transparent=True; s.render.image_settings.color_mode='RGBA'; bpy.ops.render.render(write_still=True); print('done',j['out'],round(time.time()-t0,1),'s',flush=True)
if __name__=='__main__':
    J=json.load(open(sys.argv[1])); k,n=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (0,1)
    for i,j in enumerate(J):
        if i%n==k: render(j)

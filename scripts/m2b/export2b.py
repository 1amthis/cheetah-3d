"""Blender file and web model: skin with UVs, coat texture, fur attributes, the corrective shapes, 64 bones; new eyes, cornea, whiskers; one pose per frame.
export2b.py [coat size] -> cheetah.blend, web/cheetah.glb, web/meta.json"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,os,numpy as np,bpy
from mathutils import Matrix
from rig import *; import groom as GR; from model import eyes,whiskers,NAMES,FUR; import cyc,headshots as HS,cv2
OUTD=paths.ROOT; size=int(sys.argv[1]) if len(sys.argv)>1 else 4096; POS={k:{**v['pose'],**HS.EARS.get(k,{})} for k,v in json.load(open(D+'fits2.json')).items()}; POS.update({'head_'+k:(v or {}) for k,v in HS.POSE.items()}); R=Rig(); ks,Dl=R.cor
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; col=sc.collection
def mat(n,c,r,img=None):
    m=bpy.data.materials.new(n); m.use_nodes=True; nt=m.node_tree; p=nt.nodes['Principled BSDF']; p.inputs['Base Color'].default_value=(*c,1); p.inputs['Roughness'].default_value=r
    if img: t=nt.nodes.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(img); nt.links.new(t.outputs[0],p.inputs['Base Color'])
    return m
im=cv2.imread(OUTD+f'tex/coat_{size}.png',-1); cv2.imwrite(OUTD+'tex/coat_web.jpg',im[...,:3],[1,92]); cv2.imwrite(OUTD+'web/furmask.png',cv2.resize(im[...,3],(1024,1024),interpolation=cv2.INTER_AREA)); e_=(cyc.eyetex(512)[...,::-1]*255+.5).astype(np.uint8); cv2.imwrite(OUTD+'tex/iris.png',e_)
MT={'coat':mat('coat',(1,1,1),.8,OUTD+'tex/coat_web.jpg'),1:mat('eye',(.02,.015,.01),.1),2:mat('lips',(.018,.014,.014),.28),3:mat('teeth',(.74,.66,.50),.28),4:mat('mouth',(.12,.040,.038),.35),7:mat('claw',(.30,.24,.17),.32),'iris':mat('iris',(1,1,1),.4,OUTD+'tex/iris.png'),'cornea':mat('cornea',(1,1,1),.0),'whisker':mat('whisker',(.86,.82,.74),.4)}
arm=bpy.data.armatures.new('cheetah_rig'); ao=bpy.data.objects.new('cheetah_rig',arm); col.objects.link(ao); bpy.context.view_layer.objects.active=ao; bpy.ops.object.mode_set(mode='EDIT')
NEXT={'pelvis':'l1','l1':'l2','l2':'l3','l3':'l4','l4':'t1','t1':'thorax','thorax':'neck1','neck1':'neck2','neck2':'neck3','neck3':'head',**{f'tail{i}':f'tail{i+1}' for i in range(9)}}
for s in 'LR': NEXT.update({'scap'+s:'arm'+s,'arm'+s:'fore'+s,'fore'+s:'carp'+s,'carp'+s:'fpaw'+s,'fem'+s:'tib'+s,'tib'+s:'meta'+s,'meta'+s:'hpaw'+s})
END={'head':hp(40,30,0)-B['head'][1],'jaw':hp(30,-60,0)-B['jaw'][1],'tail9':np.array([-.06,0,0])}
for b in ORDER:
    e=arm.edit_bones.new(b); h=B[b][1]; e.head=h; d=(B[NEXT[b]][1]-h) if b in NEXT else END.get(b,np.array([.035,0,0]) if 'toe' in b or 'paw' in b else (np.array([0,0,.05]) if b[:3]=='ear' else np.array([.03,0,0]))); e.tail=h+d
    if B[b][0]: e.parent=arm.edit_bones[B[b][0]]; e.use_connect=False
bpy.ops.object.mode_set(mode='OBJECT')
def add(name,V,Fc,W,mats,mi=None,uv=None,morph=False,attrs=None):
    """W: (n,64) weights or a bone name"""
    me=bpy.data.meshes.new(name); me.from_pydata(np.asarray(V,float).tolist(),[],np.asarray(Fc).tolist()); me.polygons.foreach_set('use_smooth',[True]*len(Fc)); o=bpy.data.objects.new(name,me); col.objects.link(o)
    for m in mats: me.materials.append(m)
    if mi is not None: me.polygons.foreach_set('material_index',np.asarray(mi,np.int32))
    if uv is not None: me.uv_layers.new(name='uv').data.foreach_set('uv',np.asarray(uv,np.float32).reshape(-1))
    for k,v in (attrs or {}).items(): a=me.attributes.new(k,{1:'FLOAT',2:'FLOAT2',3:'FLOAT_VECTOR'}[v.shape[1] if v.ndim>1 else 1],'POINT'); a.data.foreach_set('vector' if v.ndim>1 else 'value',v.astype(np.float32).ravel())
    if isinstance(W,str): o.vertex_groups.new(name=W).add(list(range(len(V))),1.,'REPLACE')
    else:
        for j,b in enumerate(ORDER):
            w=W[:,j]; k=np.flatnonzero(w>0)
            if len(k):
                g=o.vertex_groups.new(name=b)
                for q in np.unique(w[k]): g.add(k[w[k]==q].tolist(),float(q),'REPLACE')
    if morph:
        o.shape_key_add(name='Basis',from_mix=False)
        for k,d in zip(ks,Dl): sk=o.shape_key_add(name=k.replace(':','_'),from_mix=False); sk.slider_max=2; sk.data.foreach_set('co',(V0[:NS_]+d).astype(np.float32).ravel())
    md=o.modifiers.new('rig','ARMATURE'); md.object=ao; md.use_deform_preserve_volume=False; o.parent=ao; return o
AO=np.load(D+'ao2b.npz')['ao']; fd=GR.density(); dv=np.zeros(NS_); c_=np.zeros(NS_); [np.add.at(dv,GR.FS[:,i],fd) or np.add.at(c_,GR.FS[:,i],1) for i in range(4)]; dv/=np.maximum(c_,1)
yup=lambda v:np.stack([v[:,0],v[:,2],-v[:,1]],1)
skin=add('skin',V0[:NS_],GR.FS,R.W[:NS_],[MT['coat'],MT[2]],mi=np.where(np.isin(Z['mat'][(F<NS_).all(1)],[2]),1,0)*0,uv=GR.UVC,morph=True,attrs={'_off':yup(FUR['off']),'_comb':yup(FUR['dir']),'_grm':np.stack([dv,GR.rough(V0[:NS_]),AO[:NS_]],1),'_fur':np.stack([FUR['len']*1e-3,FUR['thick']*1e-3,GR.lookw(V0[:NS_])],1)})
Pm=np.zeros(len(V0),int); Pm[F]=Z['mat'][:,None]; keep=[n for n in NAMES[1:] if n[0][:3]!='eye']; vi=np.concatenate([np.arange(a,a+c) for _,a,c in keep]); lut=np.full(len(V0),-1); lut[vi]=np.arange(len(vi)); fi=np.flatnonzero((lut[F]>=0).all(1)); mk=[1,2,3,4,7]; parts=add('parts',V0[vi],lut[F[fi]],R.W[vi],[MT[k] for k in mk],mi=[mk.index(k) if k in mk else 1 for k in Z['mat'][fi]],attrs={'_ao':np.where(Pm[vi]==3,.9,np.where(np.isin(Pm[vi],[2,4]),.45,np.maximum(AO[vi],.5)))})
(I,Fi,uv),(C,Fc,_)=eyes(); m_=np.array([1,-1,1.])
for s,q in(('L',1),('R',-1)):
    f=lambda X:X if q>0 else X*m_; g=lambda X:X if q>0 else X[:,::-1]; add('eye'+s,f(I),g(Fi),'eye'+s,[MT['iris']],uv=(uv if q>0 else uv*[-1,1]+[1,0])[g(Fi)]); used=np.unique(Fc); l=np.full(len(C),-1); l[used]=np.arange(len(used)); add('cornea'+s,f(C[used]),l[g(Fc)],'eye'+s,[MT['cornea']])
# whiskers: three-sided tapered tubes
WV=[];WF=[]
for P_,r in whiskers():
    t=np.gradient(P_,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True); a=np.cross(t,[0,0,1.]); a/=np.linalg.norm(a,axis=1,keepdims=True); b=np.cross(t,a); o=sum(map(len,WV)); k=len(P_); rr=r*np.linspace(1,.12,k)[:,None]; WV.append(np.concatenate([P_+rr*(a*np.cos(q)+b*np.sin(q)) for q in(0,2.094,4.189)])); WF+=[(o+i+k*j,o+i+1+k*j,o+i+1+k*((j+1)%3),o+i+k*((j+1)%3)) for i in range(k-1) for j in range(3)]
add('whiskers',np.concatenate(WV),WF,'head',[MT['whisker']])
rest={b:np.array(arm.bones[b].matrix_local) for b in ORDER}
for pb in ao.pose.bones: pb.rotation_mode='QUATERNION'
def setpose(p,fr):
    M=fk(p)
    for b in ORDER:
        G=M[IX[b]]@rest[b]; par=B[b][0]; L=np.linalg.inv(rest[b])@(rest[par]@np.linalg.inv(M[IX[par]]@rest[par]) if par else np.eye(4))@G; lo,q,_=Matrix(L.tolist()).decompose(); pb=ao.pose.bones[b]; pb.location=lo; pb.rotation_quaternion=q; pb.keyframe_insert('location',frame=fr); pb.keyframe_insert('rotation_quaternion',frame=fr)
    e=expand(p)
    for k in ks: kb=skin.data.shape_keys.key_blocks[k.replace(':','_')]; kb.value=activation(k,e); kb.keyframe_insert('value',frame=fr)
names=['rest']+list(POS); err={}
for i,n in enumerate(names): setpose({} if n=='rest' else POS[n],i+1); sc.timeline_markers.new(n,frame=i+1)
sc.frame_start,sc.frame_end=1,len(names); sc.render.fps=24
for i,n in enumerate(names):
    sc.frame_set(i+1); dg=bpy.context.evaluated_depsgraph_get(); v=np.zeros(NS_*3,np.float32); skin.evaluated_get(dg).data.vertices.foreach_get('co',v); Y=R.pose({} if n=='rest' else POS[n],True)[0][:NS_]; err[n]=round(float(np.linalg.norm(v.reshape(-1,3)-Y,axis=1).max()*1000),4)
print('largest vertex difference Blender vs numpy rig, mm:',max(err.values())); sc.frame_set(1); [i.pack() for i in bpy.data.images if i.filepath]; [(setattr(f,'filepath','//tex/'+os.path.basename(f.filepath)),setattr(i,'filepath',f.filepath)) for i in bpy.data.images for f in i.packed_files]; bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUTD+'cheetah.blend',compress=True)
bpy.ops.export_scene.gltf(filepath=OUTD+'web/cheetah.glb',export_format='GLB',export_morph=True,export_morph_normal=False,export_try_sparse_sk=True,export_animations=True,export_skins=True,export_attributes=True,export_yup=True,export_image_format='AUTO',export_force_sampling=True)
json.dump(dict(poses=names,fps=24),open(OUTD+'web/meta.json','w')); print({f:round(os.path.getsize(OUTD+f)/1e6,2) for f in('cheetah.blend','web/cheetah.glb','web/furmask.png','tex/coat_web.jpg')},'MB')

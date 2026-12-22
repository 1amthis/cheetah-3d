"""UV layout for the skin and the separate parts: one island set, left and right not mirrored, head at twice the texel density. Writes data/uv2b.npz (per face corner)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import bpy,bmesh,numpy as np,sys
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
D=paths.DATA; Z=np.load(D+'mesh2a.npz',allow_pickle=True); V=Z['Vp'];F=Z['F'];ns=int(Z['nskin']);tag=Z['tag'];uv=Z['uv'];side=Z['side'];mir=Z['mir'];mat=Z['mat']
SF=(F<ns).all(1); Fs=F[SF]; nf=len(Fs); ms=mat[SF]; T=tag[Fs]; nrm=np.cross(V[Fs[:,2]]-V[Fs[:,0]],V[Fs[:,3]]-V[Fs[:,1]]); nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-12; c=V[Fs].mean(1)
e=np.sort(np.stack([Fs,np.roll(Fs,-1,1)],-1).reshape(-1,2),1); E,inv=np.unique(e,axis=0,return_inverse=True); inv=inv.reshape(-1); fid=np.repeat(np.arange(nf),4); ef=np.zeros((len(E),2),int); ef[inv,0]=fid; ef[inv[::-1],1]=fid[::-1]      # the two faces of each edge (same face twice on the lid rims)
cnt=lambda n:(np.isin(T,n)).sum(1)
lab=np.zeros(nf,int)                                    # 0 trunk 1 head 2-3 fore 4-5 hind 6 tail 7-8 ear out 9-10 ear in 11 mouth 12 lid inner 13-16 soles
u=uv[Fs][:,:,0].mean(1); s=np.sign(c[:,1]); head=(cnt(['head','nose','lid','lip'])>0)|((u<16.7)&(u>=0)&(cnt(['body','head'])==4)); lab[head]=1
fr=cnt(['fore','foretoe','dew'])>=3; hi=cnt(['hind','hindtoe'])>=3; lab[fr]=np.where(s[fr]>0,2,3); lab[hi]=np.where(s[hi]>0,4,5); lab[cnt(['tail'])>=3]=6
eo=cnt(['ear'])>=2; lab[eo]=np.where(s[eo]>0,7,8); ei=cnt(['earin'])>=3; lab[ei]=np.where(s[ei]>0,9,10); lab[(ms==4)|(ms==2)]=11; lab[cnt(['lidin'])>=3]=12
sole=(fr|hi)&(c[:,2]<.022)&(nrm[:,2]<-.45); lab[sole]=np.where(fr[sole],13,15)+(s[sole]<0)
from scipy.sparse.csgraph import connected_components
for _ in range(4):                                      # islands under 60 faces join the neighbour they share most edges with
    k=lab[ef[:,0]]==lab[ef[:,1]]; ni,isl=connected_components(csr_matrix((np.ones(k.sum()),(ef[k,0],ef[k,1])),(nf,nf)),directed=False); sz=np.bincount(isl)
    for i in np.flatnonzero(sz<60):
        a,b=isl[ef[:,0]]==i,isl[ef[:,1]]==i; nb=np.r_[lab[ef[a&~b,1]],lab[ef[b&~a,0]]]
        if len(nb) and lab[isl==i][0]!=12: lab[isl==i]=np.bincount(nb).argmax()
seam=lab[ef[:,0]]!=lab[ef[:,1]]
mid=(side[E]==0).all(1); en=(nrm[ef[:,0]]+nrm[ef[:,1]]); em_=V[E].mean(1); chin=(em_[:,0]>.58)&(em_[:,2]<.8015); seam|=mid&((en[:,2]<0)|chin)&(lab[ef[:,0]]!=11)&(np.isin(tag[E],['head','body','rump','tail','nose','lip']).all(1))&((em_[:,0]<.60)|chin)
ln=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1)
def path(a,b,cost): G=csr_matrix((np.r_[cost,cost],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(ns,ns)); d,p=dijkstra(G,indices=a,return_predecessors=True); q=[b]; [q.append(p[q[-1]]) for _ in iter(lambda:q[-1]!=a,False)]; return q
ek={tuple(x):i for i,x in enumerate(E.tolist())}
def cut(q):
    for a,b in zip(q[:-1],q[1:]):
        for x,y in((a,b),(mir[a],mir[b])): seam[ek[(min(x,y),max(x,y))]]=True
bv=lambda l0,l1:np.unique(E[(lab[ef]==l0).any(1)&np.isin(lab[ef],l1).any(1)&(lab[ef[:,0]]!=lab[ef[:,1]])])
m=V[E].mean(1)
for l,sl in((2,13),(4,15)):                             # inner side of each left leg, top to sole
    top=bv(l,[0]); bot=bv(l,[sl]); a=top[np.argmin(V[top,1]+.2*np.abs(V[top,0]-V[top,0].mean()))]; b=bot[np.argmin(V[bot,0]*1.+V[bot,1]*.4)]; cut(path(a,b,ln*(1+30*np.clip(m[:,1]-.03,0,1)*20)+np.where(m[:,1]<.004,9,0)))
rim=bv(7,[9]); base=bv(7,[1,0]); f=V[base]; a=base[np.argmax(f[:,0]-.5*f[:,2])]; r=V[rim]; b=rim[np.argmin(np.linalg.norm(r-V[a],axis=1))]; cut(path(a,b,ln))
# build in Blender and unwrap
bpy.ops.wm.read_factory_settings(use_empty=True); me=bpy.data.meshes.new('s'); me.from_pydata(V[:ns].tolist(),[],Fs.tolist()); me.uv_layers.new(name='uv'); ob=bpy.data.objects.new('s',me); bpy.context.scene.collection.objects.link(ob); bpy.context.view_layer.objects.active=ob; ob.select_set(True)
ev=np.array([x.vertices[:] for x in me.edges]); sm=np.array([seam[ek[(min(a,b),max(a,b))]] for a,b in ev]); me.edges.foreach_set('use_seam',sm); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='ANGLE_BASED',margin=.002); bpy.ops.uv.select_all(action='SELECT')
try: bpy.ops.uv.minimize_stretch(iterations=60)
except Exception as ex: print('stretch',ex)
bpy.ops.object.mode_set(mode='OBJECT'); U=np.zeros(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv',U); U=U.reshape(-1,4,2)
# islands by connectivity across non-seam edges
from scipy.sparse.csgraph import connected_components
k=~seam; ni,isl=connected_components(csr_matrix((np.ones(k.sum()),(ef[k,0],ef[k,1])),(nf,nf)),directed=False); A3=.5*np.linalg.norm(np.cross(V[Fs[:,2]]-V[Fs[:,0]],V[Fs[:,3]]-V[Fs[:,1]]),axis=1); q=U; A2=.5*np.abs((q[:,2,0]-q[:,0,0])*(q[:,3,1]-q[:,1,1])-(q[:,2,1]-q[:,0,1])*(q[:,3,0]-q[:,1,0]))
W={1:2.0,7:1.7,8:1.7,9:1.2,10:1.2,11:.55,12:.5,13:1.3,14:1.3,15:1.3,16:1.3}
print('islands',ni); 
for i in range(ni):
    f_=isl==i; w=W.get(int(np.bincount(lab[f_]).argmax()),1.); s_=np.sqrt(A3[f_].sum()/A2[f_].sum())*w; U[f_]*=s_; r=(A2[f_]*s_*s_/A3[f_])/w**2; print(i,int(np.bincount(lab[f_]).argmax()),f_.sum(),'area cm2 %.0f'%(A3[f_].sum()*1e4),'stretch p5 p50 p95',np.round(np.percentile(np.sqrt(r),(5,50,95)),2))
np.savez(paths.WORK+'uvraw.npz',U=U,isl=isl,lab=lab,A3=A3,seam=E[seam])
me.uv_layers[0].data.foreach_set('uv',U.reshape(-1)); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.0022,shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT'); q=np.zeros(U.size); me.uv_layers[0].data.foreach_get('uv',q); U=q.reshape(-1,4,2); q=U; A2=.5*np.abs((q[:,2,0]-q[:,0,0])*(q[:,3,1]-q[:,1,1])-(q[:,2,1]-q[:,0,1])*(q[:,3,0]-q[:,1,0]))
print('fill',round(A2.sum(),3),'range',U.min((0,1)),U.max((0,1)))
for l,n in((0,'trunk'),(1,'head'),(2,'fore leg'),(6,'tail')): k=lab==l; print(n,'mm per texel at 4096: %.3f'%(1000/np.sqrt(A2[k].sum()/A3[k].sum())/4096))
np.savez(D+'uv2b.npz',U=U.astype(np.float32),lab=lab,isl=isl,faces=np.flatnonzero(SF))
import cv2
im=np.zeros((1400,1400,3),np.uint8); col=np.random.RandomState(3).randint(60,230,(ni,3))
for f_,i in zip(U,isl): cv2.fillConvexPoly(im,(f_*[1400,-1400]+[0,1400]).astype(np.int32),col[i].tolist())
cv2.imwrite(paths.WORK+'uv.png',im)

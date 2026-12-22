"""Writes the finished clips into web/cheetah.glb, bones and corrective weights of a clip in one animation, and the same file as base64 text (web/cheetah-model.txt) for hosts that refuse .glb.
Blender's exporter writes the mesh, the skeleton and the still poses (export2b.py); the clips are appended here from the same pose numbers the checks measure.  addclips.py [clip ...]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,struct,base64,re; from core import *; import clips; from rig import activation,expand,fk,IX,ORDER,Rig
W=paths.WEB; NAMES=sys.argv[1:] or ['idle','walk','trot','gallop','stalk','sit','sit_idle','up_sit','lie','lie_idle','up_lie','idle_walk','walk_idle','walk_trot','trot_walk','trot_gallop','gallop_trot','walk_stalk','stalk_walk','stalk_gallop']
raw=open(W+'cheetah.glb','rb').read(); n=struct.unpack('<I',raw[12:16])[0]; j=json.loads(raw[20:20+n]); bin_=bytearray(raw[28+n:28+n+struct.unpack('<I',raw[20+n:24+n])[0]])
ex=j['asset'].get('extras')
if ex: j['animations']=j['animations'][:ex['animations']]; j['accessors']=j['accessors'][:ex['accessors']]; j['bufferViews']=j['bufferViews'][:ex['bufferViews']]; bin_=bin_[:ex['bytes']]         # clips written earlier go
while len(bin_)%4: bin_.append(0)
j['asset']['extras']=dict(animations=len(j['animations']),accessors=len(j['accessors']),bufferViews=len(j['bufferViews']),bytes=len(bin_))
def put(a,typ,norm=False,mm=False):
    a=np.asarray(a); ct={'float32':5126,'int16':5122}[a.dtype.name]; b=a.tobytes(); j['bufferViews'].append(dict(buffer=0,byteOffset=len(bin_),byteLength=len(b))); bin_.extend(b)
    while len(bin_)%4: bin_.append(0)
    k=dict(bufferView=len(j['bufferViews'])-1,componentType=ct,count=len(a) if typ!='SCALAR' else a.size,type=typ)
    if norm: k['normalized']=True
    if mm: k.update(min=[float(a.min())],max=[float(a.max())])
    j['accessors'].append(k); return len(j['accessors'])-1
def read(i):
    a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); m={'MAT4':16}[a['type']]; return np.frombuffer(bytes(bin_[o:o+a['count']*m*4]),np.float32).reshape(-1,4,4).transpose(0,2,1).astype(float)
sk=j['skins'][0]; node={x.get('name'):i for i,x in enumerate(j['nodes'])}; jn=[j['nodes'][i]['name'] for i in sk['joints']]; IB=dict(zip(jn,read(sk['inverseBindMatrices']))); RW={b:np.linalg.inv(IB[b]) for b in ORDER}; C=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]]); Ci=C.T
tn=j['meshes'][j['nodes'][node['skin']]['mesh']]['extras']['targetNames']; keys={k.replace(':','_'):k for k in Rig().cor[0]}; assert set(tn)==set(keys)
def quat(R):
    from scipy.spatial.transform import Rotation; q=Rotation.from_matrix(R).as_quat(); s=np.ones(len(q)); 
    for i in range(1,len(q)): s[i]=s[i-1]*(1 if q[i]@q[i-1]>=0 else -1)
    return q*s[:,None]
meta=json.load(open(W+'meta.json')); meta['clips']={}; from rig import LAX,LANG; meta['lids']=dict(axis=np.round(LAX,5).tolist(),turn=[round(float(x),3) for x in LANG])          # the viewer closes the eyes itself
for nm in NAMES:
    c=clips.get(nm); F_=c['frames']; loop=bool(c['loop']); P=F_+[F_[0]] if loop else F_; fps=c['fps']; t=np.arange(len(P))/fps; L={b:[] for b in ORDER}; Wt=np.zeros((len(P),len(tn)),np.float32)
    for f,p in enumerate(P):
        M=fk(p); G={b:C@M[IX[b]]@Ci@RW[b] for b in ORDER}; e=expand(p)
        for b in ORDER: L[b].append((np.linalg.inv(G[B[b][0]]) if B[b][0] else np.eye(4))@G[b])
        Wt[f]=[activation(keys[k],e) for k in tn]
    ti=put(t.astype(np.float32),'SCALAR',mm=True); one=None; S=[];Ch=[]
    def chan(nd,path,data,typ,norm=False):
        global one; const=np.abs(np.diff(data.astype(float),axis=0)).max()<(1e-6 if not norm else 2) if len(data)>1 else True
        if const and path!='weights':
            if one is None: one=put(np.zeros(1,np.float32),'SCALAR',mm=True)
            i=one; data=data[:1]
        else: i=ti
        S.append(dict(input=i,output=put(data if path!='weights' else data.reshape(-1),typ,norm),interpolation='LINEAR')); Ch.append(dict(sampler=len(S)-1,target=dict(node=nd,path=path)))
    for b in ORDER:
        A=np.array(L[b]); rest=j['nodes'][node[b]]; r0=np.array(rest.get('translation',[0,0,0])); q=quat(A[:,:3,:3]); tr=A[:,:3,3]
        if np.abs(tr-r0).max()>2e-6: chan(node[b],'translation',tr.astype(np.float32),'VEC3')
        q0=np.array(rest.get('rotation',[0,0,0,1.])); 
        if (1-np.abs(q@q0)).max()>1e-9: chan(node[b],'rotation',np.round(q*32767).astype(np.int16),'VEC4',True)
    chan(node['skin'],'weights',Wt,'SCALAR'); j['animations'].append(dict(name=nm,samplers=S,channels=Ch)); meta['clips'][nm]=dict(T=round(float(t[-1]),5),loop=loop,speed=round(float(c['speed']),5),**({'shift':c['shift']} if 'shift' in c else {}),**({'from':[c['start'][0],round(float(c['start'][1]),5)],'to':[c['end'][0],round(float(c['end'][1]),5)],'v':np.round(c['v'][::2] if len(P)%2 else c['v'],3).tolist()} if 'start' in c else {})); print(nm.ljust(9),'%.2f s, %d keys, %d channels'%(t[-1],len(P),len(Ch)))
j['buffers'][0]['byteLength']=len(bin_); js=json.dumps(j,separators=(',',':')).encode(); js+=b' '*(-len(js)%4); out=struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(bin_))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(bin_),b'BIN\0')+bytes(bin_)
open(W+'cheetah.glb','wb').write(out); open(W+'cheetah-model.txt','wb').write(base64.b64encode(out)); meta['modelBytes']=4*((len(out)+2)//3); json.dump(meta,open(W+'meta.json','w')); print('cheetah.glb %.2f MB, clips %.2f MB, text copy %.2f MB'%(len(out)/1e6,(len(bin_)-j['asset']['extras']['bytes'])/1e6,meta['modelBytes']/1e6))

"""Do the skinned vertices on the GPU agree with the Python rig? Largest and mean distance per pose, for poses played from the GLB animation."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import os,json,subprocess; from webheads import *; import bodyshots as BS; from model import *; from scipy.spatial import cKDTree
ks=sys.argv[1].split(','); s=open(paths.SCRIPTS+'m2b/webshot.mjs').read().replace("console.log('web'","fs.writeFileSync(j.out+'.json',JSON.stringify(await p.evaluate(()=>CH.verts()))); console.log('web'"); t=paths.SCRIPTS+'m2b/_chk.mjs'; J=[]
for k in ks: j=BS.job(k,0,0,120,'ck'); j.pop('pose'); J.append(j)
json.dump(J,open(W+'ck.json','w'),default=float); open(t,'w').write(s); r=subprocess.run(['node',t,W+'ck.json'],capture_output=True,text=True); os.remove(t); print(r.stderr[-500:])
for j,k in zip(J,ks):
    a=np.array(json.load(open(j['out']+'.json')),float).reshape(-1,4)[:,:3]; Y=posed(BS.pose_(k))['skin']; d=cKDTree(Y).query(a)[0]*1e3; print(k,'web to rig: mean %.3f mm, max %.3f mm'%(d.mean(),d.max()))

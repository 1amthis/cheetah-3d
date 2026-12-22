"""measures the movement as the page plays it, not as the clips hold it: pagecheck.py [buttons|curves]

buttons  presses a row of buttons at 20, 30 and 60 pictures a second and prints how far a planted paw travels over the ground
curves   walks, trots, gallops and stalks straight ahead and on curves: travel of planted paws, speed of elbows, wrists, knees and hocks, lean, head and tail

Speeds are relative to the animal. 'change' is the largest change of movement of a joint in one step of 1/120 s."""
import sys,json,subprocess,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths, numpy as np
FEET=dict(LF='ftoe0L',RF='ftoe0R',LH='htoe0L',RH='htoe0R'); LIMB={'elbow L':'foreL','elbow R':'foreR','wrist L':'carpL','wrist R':'carpR','knee L':'tibL','knee R':'tibR','hock L':'metaL','hock R':'metaR','head':'head'}; BN=list(FEET.values())+list(LIMB.values()); DOWN=.0222
ROW=[[0,'walk'],[5,'trot'],[9,'gallop'],[14,'idle'],[24,'lie'],[31,'walk'],[40,'stalk'],[46,'gallop'],[52,'walk'],[60,'sit'],[68,'trot'],[76,'idle']]
JS="""(() => { const S=CH.steer,B=S.bones,out=[]; for(const r of RUNS){ Object.assign(CH.place,{x:0,y:0,heading:0}); S.want=0; S.lookTo=null; CH.seek(r.clip,0); S.reset(); S.lean=S.leanV=S.look=S.lookV=S.a=S.av=S.e=S.ev=S.speed=0; S.A.fill(0); S.E.fill(0); const L=[],row=r.row||[]; let q=0;
 for(let i=0;i<Math.round(r.T*r.fps);i++){ const t=i/r.fps; let w=0; for(const [a,k] of r.k||[]) if(t>=a) w=k; while(q<row.length&&t>=row[q][0]) CH.play(row[q++][1]); S.want=w; CH.advance(1/r.fps); CH.mixer.getRoot().updateMatrixWorld(true); S.bend(); const o=[CH.place.x,CH.place.y,CH.place.heading,S.lean,S.look,S.a,S.e,Math.max(...S.miss)]; for(const n of BN){ const e=B[S.ix[n]].matrixWorld.elements; o.push(e[12]+CH.place.x,e[13]+CH.place.y,e[14]); } L.push(o); } out.push(L); } return JSON.stringify(out); })()"""
def run(R):
    f=paths.WORK+'pagecheck.js'; open(f,'w').write(JS.replace('RUNS',json.dumps(R)).replace('BN',json.dumps(BN))); r=subprocess.run(['node',paths.SCRIPTS+'m3/pagerun.mjs',f],capture_output=True,text=True)
    if r.returncode or not r.stdout: sys.exit(r.stderr[:1500] or 'no answer from the page')
    return [np.array(a) for a in json.loads(r.stdout)]
def travel(a,fps):
    """for every time a paw stands: how far apart its two most distant places on the ground are, mm"""
    q=a[:,8:].reshape(len(a),-1,3); o=[]
    for k,f in enumerate(FEET):
        e=np.flatnonzero(np.diff(np.r_[0,(q[:,k,2]<DOWN).astype(int),0]))
        for s,t in zip(e[::2],e[1::2]):
            z=q[s+1:t-1,k,:2]
            if len(z)>max(1,fps/20): o.append((1000*max(np.linalg.norm(z-p,axis=1).max() for p in z[::max(1,len(z)//12)]),f,s/fps))
    return sorted(o,reverse=True)
def limbs(a,fps):
    q=a[:,8:].reshape(len(a),-1,3)-np.c_[a[:,:2],np.zeros(len(a))][:,None]; c,s=np.cos(a[:,2])[:,None],np.sin(a[:,2])[:,None]; d=np.diff(np.stack([c*q[...,0]+s*q[...,1],c*q[...,1]-s*q[...,0],q[...,2]],-1),axis=0); v=np.linalg.norm(d,axis=2).max(0)*fps; j=np.linalg.norm(np.diff(d,axis=0),axis=2).max(0)*1000; n=len(FEET); return {k:(v[n+i],j[n+i]) for i,k in enumerate(LIMB)}
if __name__=='__main__':
    what=sys.argv[1] if len(sys.argv)>1 else 'curves'
    if what=='buttons':
        R=[dict(clip='idle',T=82,fps=f,row=ROW) for f in(20,30,60)]
        for r,a in zip(R,run(R)): t=travel(a,r['fps']); print('%d pictures a second: %d footfalls, largest travel of a planted paw %.1f mm (%s at %.1f s), over 5 mm: %d'%(r['fps'],len(t),*t[0],sum(x[0]>5 for x in t)))
    else:
        R=[dict(name=n,clip=n.split()[0],T=T,fps=120,k=k) for n,T,k in(('walk straight',6,[]),('walk 3 m',12,[[1,1/3]]),('walk 1.5 m, left then right',9,[[1,1/1.5],[4,-1/1.5]]),('walk 1 m',8,[[1,1]]),('trot straight',5,[]),('trot 6 m',6,[[1,1/6]]),('gallop straight',3,[]),('gallop 25 m left',5,[[1,1/25]]),('gallop 25 m right',5,[[1,-1/25]]),('gallop 25 m, left then right',5,[[1,1/25],[2.6,-1/25]]),('stalk 4 m',9,[[1,1/4]]))]
        print('%-29s %6s '%('m/s | change in mm','travel')+' '.join(k.rjust(8) for k in LIMB)+'   lean head tail(side,up) hip or blade gives')
        for r,a in zip(R,run(R)): d=np.degrees(np.abs(a[:,3:7]).max(0)); print('%-29s %6.1f '%(r['name'],travel(a,120)[0][0])+' '.join(('%.1f|%.0f'%x).rjust(8) for x in limbs(a,120).values())+'   %4.0f %4.0f %4.0f,%.0f deg %8.0f mm'%(*d,a[:,7].max()*1000))

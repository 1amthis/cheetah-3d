"""measures the movement as the page plays it, not as the clips hold it: pagecheck.py [buttons|curves|hour [number]]

buttons  presses a row of buttons at 20, 30 and 60 pictures a second and prints how far a planted paw travels over the ground
curves   walks, trots, gallops and stalks straight ahead and on curves: travel of planted paws, speed of elbows, wrists, knees and hocks, lean, head and tail
hour     lets the animal decide for itself for one hour (the number starts the dice) and prints what it did, how far it kept from trees and mound, and the travel of planted paws

Speeds are relative to the animal. 'change' is the largest change of movement of a joint in one step of 1/120 s."""
import sys,json,subprocess,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths, numpy as np
FEET=dict(LF='ftoe0L',RF='ftoe0R',LH='htoe0L',RH='htoe0R'); LIMB={'elbow L':'foreL','elbow R':'foreR','wrist L':'carpL','wrist R':'carpR','knee L':'tibL','knee R':'tibR','hock L':'metaL','hock R':'metaR','head':'head'}; BN=list(FEET.values())+list(LIMB.values()); DOWN=.0222
ROW=[[0,'walk'],[5,'trot'],[9,'gallop'],[14,'idle'],[24,'lie'],[31,'walk'],[40,'stalk'],[46,'gallop'],[52,'walk'],[60,'sit'],[68,'trot'],[76,'idle']]
JS="""(() => { const S=CH.steer,B=S.bones,out=[]; for(const r of RUNS){ Object.assign(CH.place,{x:0,y:0,heading:0}); S.want=0; S.lookTo=null; CH.seek(r.clip,0); CH.life.seed(1); CH.life.quiet=true; S.reset(); S.lean=S.leanV=S.look=S.a=S.av=S.e=S.ev=S.speed=0; S.A.fill(0); S.E.fill(0); const L=[],row=r.row||[]; let q=0;
 for(let i=0;i<Math.round(r.T*r.fps);i++){ const t=i/r.fps; let w=0; for(const [a,k] of r.k||[]) if(t>=a) w=k; while(q<row.length&&t>=row[q][0]) CH.play(row[q++][1]); S.want=w; CH.advance(1/r.fps); CH.mixer.getRoot().updateMatrixWorld(true); S.bend(); const o=[CH.place.x,CH.place.y,CH.place.heading,S.lean,S.look,S.a,S.e,Math.max(...S.miss)]; for(const n of BN){ const e=B[S.ix[n]].matrixWorld.elements; o.push(e[12]+CH.place.x,e[13]+CH.place.y,e[14]); } L.push(o); } out.push(L); } return JSON.stringify(out); })()"""
HOUR="""(() => { const B=CH.brain(),L=CH.life,S=CH.steer,dice=n=>{ let s=n*7919%2147483647; return ()=>(s=s*16807%2147483647)/2147483647; }; L.seed(SEED); Object.assign(CH.place,CH.setting().begin(),{heading:0}); CH.seek('idle',0); S.reset(); B.rand=dice(SEED); B.start();
 const FPS=30, trees=CH.setting().trees, m=B.land.mound, o={tree:1e9,mound:1e9,picture:1e9,middle:0,walked:0,blinks:0,fast:0,time:{},feet:0,over:0,travel:0,path:[]}, far=B.land.no.filter(n=>n[2]===45), foot=FEET.map(n=>({i:S.ix[n],on:false})); let blink=L.blinkAt;
 for(let i=0;i<SECONDS*FPS;i++){ CH.advance(1/FPS); CH.mixer.getRoot().updateMatrixWorld(true); S.bend(); const {x,y}=CH.place, d=(a,b)=>Math.hypot(x-a,y-b), c=B.clip(); for(const t of trees) o.tree=Math.min(o.tree,d(t.x,t.y)); for(const f of far) o.picture=Math.min(o.picture,d(f[0],f[1])); o.mound=Math.min(o.mound,d(m.x,m.y)); o.middle=Math.max(o.middle,d(B.land.x,B.land.y)); o.time[c]=(o.time[c]||0)+1/FPS; o.walked+=S.speed/FPS; o.fast=Math.max(o.fast,S.speed); if(L.blinkAt!==blink){ blink=L.blinkAt; o.blinks++; } if(i%FPS===0) o.path.push([+x.toFixed(1),+y.toFixed(1)]);
  for(const f of foot){ const e=S.bones[f.i].matrixWorld.elements, X=e[12]+x, Y=e[13]+y; if(e[14]<DOWN){ if(!f.on){ f.on=true; f.n=0; } f.n++; if(f.n===2){ f.x=X; f.y=Y; f.m=0; f.was=0; } else if(f.n>2){ f.was=f.m; f.m=Math.max(f.m,1000*Math.hypot(X-f.x,Y-f.y)); } } else if(f.on){ f.on=false; if(f.n>4){ o.feet++; if(f.was>5) o.over++; if(f.was>o.travel){ o.travel=f.was; o.at=[+B.t.toFixed(1),c]; } } } } }
 return JSON.stringify({...o,log:B.log,chases:B.chases,gives:B.gives}); })()"""
def run(R): return [np.array(a) for a in ask(JS.replace('RUNS',json.dumps(R)).replace('BN',json.dumps(BN)))]
def ask(code):
    f=paths.WORK+'pagecheck.js'; open(f,'w').write(code); r=subprocess.run(['node',paths.SCRIPTS+'m3/pagerun.mjs',f],capture_output=True,text=True)
    if r.returncode or not r.stdout: sys.exit(r.stderr[:1500] or 'no answer from the page')
    return json.loads(r.stdout)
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
    elif what=='hour':
        d=ask(HOUR.replace('SEED',sys.argv[2] if len(sys.argv)>2 else '3').replace('SECONDS','3600').replace('FEET',json.dumps(list(FEET.values()))).replace('DOWN',str(DOWN))); json.dump(d,open(paths.WORK+'hour.json','w')); L=[e for e in d['log'] if e[1] not in('notices something','freeze')]; clock=lambda t:'%02d:%02d'%(t//60,t%60)
        for a,b in zip(L,L[1:]+[[3600]]): print('%s  %4.0f s  %s%s'%(clock(a[0]),b[0]-a[0],a[1],' ('+a[2]+')' if a[2] else ''))
        G=dict(lying=('lie','lie_idle','up_lie'),sitting=('sit','sit_idle','up_sit'),standing=('idle',),walking=('walk','idle_walk','walk_idle','trot_walk','stalk_walk'),trotting=('trot','walk_trot'),stalking=('stalk','walk_stalk'),galloping=('gallop','trot_gallop','stalk_gallop','gallop_trot')); T=d['time']; print('\nshare of the hour: '+', '.join('%s %.0f %%'%(k,sum(T.get(c,0) for c in v)/36) for k,v in G.items())); n=lambda w:sum(e[1]==w for e in d['log'])
        print('%.0f m in all, fastest %.1f m/s; %d stalks, %d of them given up, %d sprints; noticed something %d times; %.1f blinks a minute'%(d['walked'],d['fast'],n('stalk'),n('gives up'),n('sprint'),n('notices something'),d['blinks']/60))
        s=[e[0] for e in L if e[1]=='sprint']; print('sprints at '+', '.join(map(clock,s))+'; shortest time between two: %.1f minutes'%(min(np.diff(s))/60 if len(s)>1 else 0)); print('nearest it came: to a trunk %.1f m, to the middle of the mound %.1f m, to a flat picture of a tree %.0f m; farthest from the middle of the plain %.0f m'%(d['tree'],d['mound'],d['picture'],d['middle'])); print('%d footfalls, largest travel of a planted paw %.1f mm (%s), over 5 mm: %d'%(d['feet'],d['travel'],d['at'],d['over']))
    else:
        R=[dict(name=n,clip=n.split()[0],T=T,fps=120,k=k) for n,T,k in(('walk straight',6,[]),('walk 3 m',12,[[1,1/3]]),('walk 1.5 m, left then right',9,[[1,1/1.5],[4,-1/1.5]]),('walk 1 m',8,[[1,1]]),('trot straight',5,[]),('trot 6 m',6,[[1,1/6]]),('gallop straight',3,[]),('gallop 25 m left',5,[[1,1/25]]),('gallop 25 m right',5,[[1,-1/25]]),('gallop 25 m, left then right',5,[[1,1/25],[2.6,-1/25]]),('stalk 4 m',9,[[1,1/4]]))]
        print('%-29s %6s '%('m/s | change in mm','travel')+' '.join(k.rjust(8) for k in LIMB)+'   lean head tail(side,up) hip or blade gives')
        for r,a in zip(R,run(R)): d=np.degrees(np.abs(a[:,3:7]).max(0)); print('%-29s %6.1f '%(r['name'],travel(a,120)[0][0])+' '.join(('%.1f|%.0f'%x).rjust(8) for x in limbs(a,120).values())+'   %4.0f %4.0f %4.0f,%.0f deg %8.0f mm'%(*d,a[:,7].max()*1000))

"""Close-up comparison sheets -> out/m2c/. sheets2c.py heads|profiles|chin|ears|paws|lineup [web]  (web = web viewer only, quick)"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import sheets2b as S2; from sheets2b import *; import headviews as HV; from fit2 import project; import skinm as SK
S2.OUT=paths.OUT+'m2c/'; os.makedirs(S2.OUT,exist_ok=True); WEB='web' in sys.argv
PB={'n618':None,'n151':None,'o47':None}
def headbox(k,pad=.16):
    """square photo window round the head, from the model fitted to this photo"""
    f=BS.SH.fitobj(k); X=BS.SH.RIGG.pose(BS.pose_(k),True)[0]; Z=np.load(paths.DATA+'mesh2a.npz',allow_pickle=True); t=Z['tag']; Q=HV.Face.toh(Z['V'][:len(t)]); m=np.isin(t[:len(Q)],['head','nose','lip','ear'])&(Q[:,0]<330); p=project(X[:len(t)][m],f.x[:6],f.D); x0,y0=p.min(0); x1,y1=p.max(0); s=max(x1-x0,y1-y0)*(1+2*pad); cx,cy=(x0+x1)/2,(y0+y1)/2; return [int(v) for v in (cx-s/2,cy-s/2,cx+s/2,cy+s/2)]
def profiles(ks=('n618','n151','o47'),px=640,sm=96):
    J=[];B=[]
    for k in ks: b=headbox(k); h,w=cv2.imread(paths.photo(BS.SH.SP[k]['photo'])).shape[:2]; b=[max(0,b[0]),max(0,b[1]),min(w,b[2]),min(h,b[3])]; j=BS.job(k,900000,sm,px,'sp',box=b); j['pose']={**j['pose'],'blinkL':.05,'blinkR':.05}; M_=SK.fk(j['pose'])[SK.IX['head']]; c_=(M_@np.r_[HS.hp(130,20,0),1.])[:3]; j['region']=dict(c=c_.tolist(),r=.27); J.append(j); B.append(b)
    if not WEB: cycles(J,'sp')
    Wb=webimg(J,'sp'); R=[]
    for k,j,w,b in zip(ks,J,Wb,B): ph=BS.photo(k,(j['w'],j['h']),b); bg=BS.bgcol(k,ph,b); R.append([lab(ph,k+' photo')]+([] if WEB else [lab(over(j['out'],bg,*BS.GRADE.get(k,(1.,0.))),'Cycles')])+[lab(overw(w,(j['w'],j['h']),bg),'web, high setting')])
    grid(R,'2_profiles.jpg')
def heads(ks=('n614','o270','o46','o207'),px=620,sm=96):
    J=HS.jobs(ks,900000,sm,px,'sh')
    if not WEB: cycles(J,'sh')
    Wb=webimg(J,'sh'); R=[]
    for k,j,w in zip(ks,J,Wb): ph=HS.photo(k,(j['w'],j['h'])); bg=HS.bgcol(ph); R.append([lab(ph,k+' photo')]+([] if WEB else [lab(over(j['out'],bg),'Cycles')])+[lab(overw(w,(j['w'],j['h']),bg),'web, high setting')])
    grid(R if not WEB else [R[0]+R[1],R[2]+R[3]],'1_heads.jpg')
def views(names,px,sm,tag,hair=1200000):
    J=[]
    for n in names: tg,d,w=HV.VW[n]; c=np.array(HV.HS_hp(*tg)); d=np.array(d,float); d/=np.linalg.norm(d); J.append(dict(w=px,h=px,cam=dict(loc=(c+d*2.5).tolist(),target=c.tolist(),ortho=w,roll=0),light=HV.L,pose={'blinkL':.13,'blinkR':.13},out=W+f'{tag}_{n}.png',samples=sm,hair=hair,threads=4,rad=.055 if w<.13 else .085,denoise=1,region=dict(c=c.tolist(),r=max(.07,w*.8))))
    if not WEB: cycles(J,tag)
    Wb=webimg(J,tag); bg=np.array([125,140,130.]); return [(None if WEB else over(j['out'],bg),overw(w,(px,px),bg)) for j,w in zip(J,Wb)]
def refcrop(k,box,px):
    import glob; a=cv2.imread(paths.photo(k)); x0,y0,x1,y1=box; a=a[y0:y1,x0:x1]; s=px/max(a.shape[:2]); a=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC if s>1 else cv2.INTER_AREA); h,w=a.shape[:2]; return np.pad(a,(((px-h)//2,px-h-(px-h)//2),((px-w)//2,px-w-(px-w)//2),(0,0)),constant_values=30)
def close3(names,refs,name,tag,px=520,sm=96):
    V=views(names,px,sm,tag); R=[]
    for (k,b,t),(c,w) in zip(refs,V): R.append([lab(refcrop(k,b,px),f'{k} photo (enlarged), {t}')]+([] if WEB else [lab(c,'Cycles, rest pose')])+[lab(w,'web, rest pose')])
    grid(R,name)
def chin(): close3(('chin','whisk','prof20'),(('n614',(400,540,800,870),'chin'),('o46',(335,350,690,560),'whiskers'),('o11',(200,60,700,480),'whole head')),'3_chin_whiskers.jpg','ch')
def ears(): close3(('earfront','earside','earback'),(('n614',(50,120,290,490),'front'),('n618',(296,122,352,192),'side'),('n151',(706,52,776,132),'back')),'4_ears.jpg','er')
def paws(px=520,sm=80):
    import pawviews as PV; J=PV.jobs_(px); P=[{},{},{}]+[PV.SH.FT[k]['pose'] for k in('g67','g70','g72')]
    for i,(j,p) in enumerate(zip(J,P)): j.update(pose=p,out=W+f'pc_{i}.png',samples=sm,hair=900000,threads=4,rad=.07,denoise=1,region=dict(c=j['cam']['target'],r=.17)); j.pop('skin')
    Jc=[J[0],J[3]]
    if not WEB: cycles(Jc,'pc')
    Wb=webimg(J,'pc'); bg=np.array([125,140,130.]); X=[overw(w,(px,px),bg) for w in Wb]; T=('standing, front','standing, side','hind, standing','gallop g67, fore','gallop g70, hind','gallop g72, fore')
    grid([[lab(refcrop('n106',(180,850,330,960),px),'n106 photo (enlarged)')]+([] if WEB else [lab(over(j['out'],bg),'Cycles, '+t) for j,t in zip(Jc,('standing','gallop g67'))]),[lab(X[i],'web, '+T[i]) for i in range(3)],[lab(X[i],'web, '+T[i]) for i in range(3,6)]],'5_paws.jpg')
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a in globals() and a not in('web','reuse'): globals()[a]()

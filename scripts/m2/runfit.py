"""runfit.py keys [--head]: fit each, save data/fits2.json, sheet photo | clay | outline overlay"""
import sys
from fit2 import *; import views as VW
SP=json.load(open(D+'fit_specs2.json')); FP=D+'fits2.json'
def ign(sp):
    m=np.zeros((sp['h'],sp['w']),np.uint8)
    for p in sp.get('ignore',[]): cv2.fillPoly(m,[np.array(p,np.int32)],255)
    return m
def one(k,free=False,verbose=1):
    sp=SP[k]; f=Fit(sp,GAL if k[0]=='g' else SIG0,free); f.solve(); mask=cv2.imread(paths.mask(k),0); ig=ign(sp); i0=f.iou(mask,ig); f.icp(mask,ig,rounds=sp.get('rounds',8),ws=sp.get('ws',1.)); f.wl=.5; f.icp(mask,ig,rounds=4,ws=1.4,rmax=.05); i1=f.iou(mask,ig)
    if verbose: e=f.err(); print(k,'az %.0f el %.1f scale %.0f roll %.1f dist %.1f | iou joints %.3f outline %.3f | joint px mean %.1f'%(f.x[0],f.x[1],np.exp(f.x[2]),f.x[5],f.D,i0,i1,np.mean(list(e.values()))),'hs %.3f'%np.exp(f.x[-1]*.06) if free else '',sorted(e.items(),key=lambda t:-t[1])[:3],flush=True)
    return f,mask,ig,i1
def panel(k,f,mask,ig,H=430):
    sp=SP[k]; ph=cv2.imread(paths.photo(sp['photo'])); a=cv2.imread(W_+f'fx_{k}.png',-1); al=a[...,3:]/255.; cl=(a[...,:3]*al+np.array([150,140,130])*(1-al)).astype(np.uint8); ov=ph.copy(); lw=max(1,int(sp['h']/500))
    ov=(ov*.85).astype(np.uint8); cs,_=cv2.findContours((mask>127).astype(np.uint8),0,1); cv2.drawContours(ov,cs,-1,(80,255,80),lw+1); cs,_=cv2.findContours((a[...,3]>127).astype(np.uint8),0,1); cv2.drawContours(ov,cs,-1,(255,60,255),lw+1); x0,y0,x1,y1=sp.get('crop',[0,0,sp['w'],sp['h']]); r=np.concatenate([q[y0:y1,x0:x1] for q in(ph,cl,ov)],1 if (y1-y0)>=.55*(x1-x0) or 1 else 0); r=cv2.resize(r,(int(r.shape[1]*H/r.shape[0]),H),interpolation=cv2.INTER_AREA); return r
if __name__=='__main__':
    keys=[a for a in sys.argv[1].split(',')]; R=json.load(open(FP)) if os.path.exists(FP) else {}; J=[];C=[]
    for k in keys:
        f,mask,ig,i1=one(k); R[k]=dict(pose={q:round(v,2) for q,v in f.pose(f.x).items()},cam=f.x[:6].tolist(),dist=f.D,iou=round(i1,4)); J.append(f.job(k)); C.append((k,f,mask,ig))
    json.dump(R,open(FP,'w'),indent=0) if len(sys.argv)<3 else json.dump(R,open(sys.argv[2],'w')); VW.render(J,'fx'+keys[0]); P_=[panel(*c) for c in C]; w=max(p.shape[1] for p in P_); cv2.imwrite(W_+os.environ.get('OUT','fits.jpg'),np.concatenate([np.pad(p,((0,4),(0,w-p.shape[1]),(0,0))) for p in P_]),[1,88])

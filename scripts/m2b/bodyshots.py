"""photo | Cycles bodies at the fitted cameras. bodyshots.py out.jpg keys [hairs] [samples] [height px]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import headshots as HS,json,cv2,numpy as np; from headshots import over,run
import sheets as SH
# window (photo px) and light by eye from each photo, in camera axes (right, up, toward the camera)
L0=dict(soft=.03,keycol=(1,.93,.82),skycol=(.70,.79,.92),ground=(.34,.31,.22),fill=0)
GRADE={'n618':(.6,.05),'n501':(1.,.0)}
LIGHT={'n618':dict(L0,keydir=(.25,1,.45),key=4.2,soft=.35,sky=1.25,skycol=(.74,.80,.92)),'n151':dict(L0,keydir=(-.05,.80,.70),key=4.0,keycol=(1,.84,.60),sky=.70,skycol=(.72,.76,.86),ground=(.85,.70,.44)),'n501':dict(L0,keydir=(-.4,.9,.35),key=3.8,keycol=(1,.98,.95),skycol=(.80,.84,.92),sky=1.2),'n87':dict(L0,keydir=(.95,.45,-.05),key=5.5,keycol=(1,.70,.36),sky=.85,skycol=(.80,.72,.60),ground=(.62,.44,.24)),'o47':dict(L0,keydir=(-.3,.8,.7),key=3.0,sky=1.0,soft=.3,ground=(.42,.28,.20)),'g69':dict(L0,keydir=(-.3,1,.4),key=3.2,sky=.75),'n106':dict(L0,keydir=(-.3,1,.5),key=2.5,sky=.8),'n531':dict(L0,keydir=(-.3,1,.5),key=2.5,sky=.8)}
def crop(k,pad=.06):
    m=cv2.imread(paths.mask(k),0); ys,xs=np.where(m>127); x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max(); p=int(pad*max(x1-x0,y1-y0)); h,w=m.shape; return max(0,x0-p),max(0,y0-p),min(w,x1+p),min(h,y1+p)
EARS=HS.EARS
def pose_(k): return {**SH.FT[k]['pose'],**EARS.get(k,{})}
def job(k,hair,samples,H=560,tag='bs',box=None,**kw):
    f=SH.fitobj(k); j=f.job('B'+k,X=np.zeros((1,3)) if 0 else SH.RIGG.pose(pose_(k),True)[0]); x0,y0,x1,y1=box or crop(k); w,h=j['w'],j['h']; m=max(w,h); c=dict(j['cam']); W,Ht=x1-x0,y1-y0; M=max(W,Ht); s=H/Ht
    c['lens']=c['lens']*m/M; c['sx']=(c['sx']*m+((x0+x1)/2-w/2))/M; c['sy']=(c['sy']*m-((y0+y1)/2-h/2))/M; d=dict(w=int(W*s),h=int(Ht*s),cam=c,out=HS.W+f'{tag}_{k}.png',samples=samples,hair=hair,threads=4,light=LIGHT.get(k,LIGHT['n618']),pose=pose_(k),poseName=k,rad=.085,denoise=1); d.update(kw); return d
def photo(k,wh,box=None): x0,y0,x1,y1=box or crop(k); a=cv2.imread(paths.photo(SH.SP[k]['photo']))[y0:y1,x0:x1]; return cv2.resize(a,wh,interpolation=cv2.INTER_CUBIC if wh[0]>a.shape[1] else cv2.INTER_AREA)
def bgcol(k,ph,box=None): x0,y0,x1,y1=box or crop(k); m=cv2.resize(cv2.imread(paths.mask(k),0)[y0:y1,x0:x1],(ph.shape[1],ph.shape[0])); m=cv2.dilate(m,np.ones((9,9))); return np.median(ph[m<10],0) if (m<10).any() else np.array([120,140,140.])
if __name__=='__main__':
    ks=sys.argv[2].split(','); a=[int(x) for x in sys.argv[3:]]+[900000,40,560][len(sys.argv)-3:]; J=[job(k,a[0],a[1],a[2]) for k in ks]; run(J,1,'bs'); R=[]
    for k,j in zip(ks,J): ph=photo(k,(j['w'],j['h'])); R.append(np.concatenate([ph,over(j['out'],bgcol(k,ph),*GRADE.get(k,(1.,0.)))],1))
    w=max(r.shape[1] for r in R); cv2.imwrite(sys.argv[1],np.concatenate([np.pad(r,((0,4),(0,w-r.shape[1]),(0,0))) for r in R]),[1,92])

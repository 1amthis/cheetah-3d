"""Comparison sheets for coat and fur -> out/m2b/.  sheets2b.py heads|eyes|bodies|close|flanks|lineup|gallop|settings ... (Cycles pictures are kept in work/ and reused with `reuse`)"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json,os
import headshots as HS,bodyshots as BS,closeups as CU,cv2,numpy as np; from headshots import over,run,W; from webheads import web; from skinm import skinm; from PIL import Image,ImageDraw,ImageFont
OUT=paths.OUT+'m2b/'; os.makedirs(OUT,exist_ok=True); FN=ImageFont.truetype(paths.font(),17); [paths.photo(k) for k in('n614','n618','n66') if __name__=='__main__']; REUSE='reuse' in sys.argv; Q=''
def lab(a,t):
    im=Image.new('RGB',(a.shape[1],a.shape[0]+28),(20,22,24)); im.paste(Image.fromarray(a[...,::-1].copy()),(0,28)); ImageDraw.Draw(im).text((6,4),t,fill=(240,240,235),font=FN); return np.array(im)[...,::-1]
def grid(rows,name,q=90):
    w=max(sum(a.shape[1]+4 for a in r) for r in rows); R=[]
    for r in rows: h=max(a.shape[0] for a in r)+4; c=np.concatenate([np.pad(a,((0,h-a.shape[0]),(0,4),(0,0)),constant_values=22) for a in r],1); R.append(np.pad(c,((0,0),(0,w-c.shape[1]),(0,0)),constant_values=22))
    cv2.imwrite(OUT+name,np.concatenate(R),[1,q]); print(OUT+name,flush=True)
def webimg(J,tag,c=None,q=''):
    """the same jobs in the web viewer"""
    G=[]
    for i,j in enumerate(J):
        d={k:v for k,v in j.items() if k in('w','h','cam','light')}; d['light']=dict(j['light'],contrast=(c[i][0] if c else 1.)); d.update(dpr=2,skin=skinm(j.get('pose') or {}),out=j['out'].replace('.png','_web.png')); G.append(d)
    web(G,q); return [d['out'] for d in G]
def overw(p,wh,bg,lift=0.): a=cv2.resize(cv2.imread(p,-1),wh,interpolation=cv2.INTER_AREA).astype(float); al=a[...,3:]/255; return ((lift+(1-lift)*a[...,:3]/255)*255*al+bg*(1-al)).astype(np.uint8)
def cycles(J,n):
    J=[j for j in J if not(REUSE and os.path.exists(j['out']))]
    if J: run(J,1,n)
def heads(ks=('n614','o270','o46','o207'),px=620,sm=96):
    J=HS.jobs(ks,900000,sm,px,'sh'); cycles(J,'sh'); Wb=webimg(J,'sh'); R=[]
    for k,j,w in zip(ks,J,Wb): ph=HS.photo(k,(j['w'],j['h'])); bg=HS.bgcol(ph); R.append([lab(ph,k+' photo'),lab(over(j['out'],bg),'Cycles'),lab(overw(w,(j['w'],j['h']),bg),'web, high setting')])
    grid(R,'1_heads.jpg')
def eyes(px=620,sm=128):
    R=[]
    for k,c in (('n614',EYE['n614']),('o46',EYE['o46'])):
        old=dict(HS.CROP); HS.CROP[k]=c; j=HS.jobs([k],1400000,sm,px,'se')[0]; loc=np.array(j['cam']['target']); M=np.array(j['cam']['R']); ce=np.array(HS.hp(60,20,0)); t=loc-M[:,2]*((loc-ce)@M[:,2]); j['region']=dict(c=t.tolist(),r=max(.075,j['cam']['ortho']*.85)); j['rad']=.04; cycles([j],'se'); w=webimg([j],'se')[0]; ph=HS.photo(k,(j['w'],j['h'])); bg=HS.bgcol(ph); R.append([lab(ph,k+' photo (enlarged)'),lab(over(j['out'],bg),'Cycles'),lab(overw(w,(j['w'],j['h']),bg),'web, high setting')]); HS.CROP=old
    grid(R,'2_eyes.jpg')
EYE={'n614':(560,300,830,470),'o46':(500,225,690,345)}
def bodies(ks=('n618','n151','n501','n87','o47'),H=430,sm=64):
    J=[BS.job(k,1300000,sm,H,'sb') for k in ks]; cycles(J,'sb'); G=[BS.GRADE.get(k,(1.,0.)) for k in ks]; Wb=webimg(J,'sb',G); R=[]
    for k,j,w,g in zip(ks,J,Wb,G): ph=BS.photo(k,(j['w'],j['h'])); bg=BS.bgcol(k,ph); R.append([lab(ph,k+' photo'),lab(over(j['out'],bg,*g),'Cycles'),lab(overw(w,(j['w'],j['h']),bg,g[1]),'web, high')])
    grid([R[0],R[1],R[2],R[3]+R[4]] if len(R)==5 else R,'3_bodies.jpg')
def close(sm=96,px=560):
    ks=['coat','tail','paws']; J=[CU.job(k,CU.HN[k],sm,px,'sc') for k in ks]; cycles(J,'sc'); Wb=webimg(J,'sc',[(.8,0)]*3); R=[]
    for k,j,w in zip(ks,J,Wb): ph=CU.photo(k,px); bg=np.median(ph[:10].reshape(-1,3),0); R.append([lab(ph,CU.C[k]['ph']+' photo'),lab(over(j['out'],bg,.8),'Cycles'),lab(overw(w,(j['w'],j['h']),bg),'web, high')])
    grid(R,'4_closeups.jpg')
def flanks(sm=48,H=430):
    L=dict(BS.L0,keydir=(-.3,1,.6),key=3.4,sky=.9); R=[]; J=[]
    for s,n in ((1,'left'),(-1,'right')): J.append(dict(w=int(H*1.62),h=H,cam=dict(loc=[-.12,s*4,.62],target=[-.12,0,.42],ortho=1.62),out=W+f'sf_{n}.png',samples=sm,hair=1100000,threads=4,light=L,pose=HS.ears((40,20,0)),rad=.08,denoise=1))
    cycles(J,'sf'); bg=np.array([138,150,146.]); Wb=webimg(J,'sf'); grid([[lab(over(j['out'],bg),f'{n} side, Cycles') for j,n in zip(J,('left','right'))],[lab(overw(w,(j['w'],j['h']),bg),f'{n} side, web') for j,w,n in zip(J,Wb,('left','right'))]],'5_flanks.jpg')
def bokeh(h,w,cols,seed,s=1.):
    """an out-of-focus background made of noise, so the line-up does not give itself away by a flat colour"""
    R=np.random.RandomState(seed); a=np.zeros((h,w,3)); cols=np.array(cols,float)[:,::-1]; g=lambda k:(lambda q:(q-q.min())/(q.max()-q.min()))(cv2.GaussianBlur(R.randn(h+160,w+160),(0,0),k*s)[80:-80,80:-80]); f,e=g(46),g(17); y=np.linspace(0,1,h)[:,None]
    m=np.clip(.62*f+.38*y+.0*e,0,1)[...,None]; a=cols[0]*(1-m)+cols[1]*m; return a*(1-.22*e[...,None])+cols[2]*.22*e[...,None]
def finish(p,bg,web_=False,blur=.55,grain=2.2,c=1.,seed=3):
    a=cv2.imread(p,-1).astype(float); al=a[...,3:]/255; x=(a[...,:3]/255 if web_ else HS.curve(a[...,:3]/255,c))*255*al+bg*(1-al); x=cv2.GaussianBlur(x,(0,0),blur); R=np.random.RandomState(seed); return np.clip(x+cv2.GaussianBlur(R.randn(*x.shape[:2]),(0,0),.7)[...,None]*grain*1.6,0,255).astype(np.uint8)
def lineup(sm=110,S=430):
    """two rows of four crops, one of mine in each row, not marked in the picture; the report says which"""
    im=lambda k,b:cv2.resize(cv2.imread(paths.photo(k))[b[1]:b[1]+b[2],b[0]:b[0]+b[2]],(S,S),interpolation=cv2.INTER_AREA if b[2]>=S else cv2.INTER_CUBIC)
    j1=BS.job('n569',1500000,sm,S,'sl',box=LB); j1['light']=dict(BS.L0,keydir=(-.35,.85,.30),key=4.6,keycol=(1,.90,.72),sky=.75,ground=(.44,.40,.22)); j1['denoise']=1
    d=np.array([.86,.50,.10]); d/=np.linalg.norm(d); tg=np.array(HS.hp(138,2,0)); j2=dict(w=S,h=S,cam=dict(loc=(tg+d*3).tolist(),target=tg.tolist(),ortho=.262,roll=-4),out=W+'sl_head.png',samples=sm,hair=1000000,threads=4,region=dict(c=list(HS.hp(130,20,0)),r=.24),rad=.08,light=dict(BS.L0,keydir=(-.45,.85,.60),key=3.2,keycol=(1,.92,.78),sky=.95,ground=(.42,.40,.26)),pose=dict(HS.ears((35,25,0),(55,20,0)),jaw=1.5,blinkL=.13,blinkR=.13))
    cycles([j1,j2],'sl'); a=finish(j1['out'],bokeh(S,S,((150,152,120),(118,128,84),(170,166,130)),5)); b=finish(j2['out'],bokeh(S,S,((126,142,96),(150,146,104),(92,112,66)),9))
    r1=[im('n151',(330,150,330)),im('n383',(0,70,470)),im('n618',(560,60,400))]; r2=[im('o46',(330,60,570)),im('n614',(80,20,860)),im('o207',(90,70,590))]; import random; X=[(x,'photo') for x in r1+r2]+[(a,'model, body'),(b,'model, head')]; random.SystemRandom().shuffle(X); f=lambda r:np.concatenate([np.pad(x,((0,8),(0,8),(0,0)),constant_values=22) for x,_ in r],1); r1,r2=X[:4],X[4:]; open(OUT+'6_lineup_answer.txt','w').write('left to right, top row then bottom row\n'+'\n'.join(n for _,n in X)+'\n'); cv2.imwrite(OUT+'6_lineup.jpg',np.concatenate([f(r1),f(r2)]),[1,90]); print(OUT+'6_lineup.jpg')
LB=(330,120,720,510); SLOT=(1,3)
def gallop(H=470):
    """web only: rest (three-quarter view) and a gallop pose from the exported animation; then the settings compared"""
    L=dict(BS.L0,keydir=(-.35,.8,.55),key=3.4,sky=.85); bg=np.array([138,150,146.]); T=[-.10,0,.42]; d=np.array([.55,.80,.20]); d/=np.linalg.norm(d); a=dict(w=int(H*1.5),h=H,cam=dict(loc=(np.array(T)+d*5).tolist(),target=T,lens=105),light=L,poseName='rest',out=W+'sg_rest.png',dpr=2)
    g=BS.job(GK,0,0,H,'sg'); g=dict(w=g['w'],h=g['h'],cam=g['cam'],light=L,poseName=GK,out=W+'sg_gallop.png',dpr=2); s1=web([a,g],'q=high'); R=[[lab(overw(j['out'],(j['w'],j['h']),bg),n) for j,n in((a,'web, high: rest'),(g,'web, high: gallop '+GK))]]
    a2=dict(a,out=W+'sg_rest_lo.png',dpr=1); g2=dict(g,out=W+'sg_gallop_lo.png',dpr=1); s2=web([a2,g2],'q=low'); R.append([lab(overw(j['out'],(j['w'],j['h']),bg),n) for j,n in((a2,'web, low: rest'),(g2,'web, low: gallop '+GK))]); grid(R,'7_web_rest_gallop.jpg'); open(W+'webstats.txt','w').write(s1+s2)
GK='g67'
def settings(H=430):
    R=[]; bg=np.array([138,150,146.])
    for nm,q,dp in (('24 shells, no hairs','layers=0&shells=24',2),('hairs, low setting','q=low',1),('hairs, high setting','q=high',2)):
        J=[BS.job('n618',0,0,H,'sq'),BS.job('n618',0,0,H,'sq',box=(330,140,560,330))]
        for i,j in enumerate(J): j['out']=W+f'sq_{dp}{i}.png'; j['dpr']=dp; j['skin']=skinm(j.pop('pose'))
        web(J,q); R.append([lab(overw(j['out'],(j['w'],j['h']),bg),nm) for j in J])
    grid(R,'8_web_settings.jpg')
if __name__=='__main__':
    for f in sys.argv[1:]:
        if f!='reuse': globals()[f]()

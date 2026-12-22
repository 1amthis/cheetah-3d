"""Comparison sheets for the shape and the rig -> out/m2a/.  sheets.py photos|gallop|rest|head|paws|wire|neutral|mouth|all"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import glob,json; from runfit import *; import views as VW, headcmp as HC
from PIL import Image,ImageDraw,ImageFont
OUT=paths.OUT+'m2a/'; os.makedirs(OUT,exist_ok=True); FT=json.load(open(FP)); RIGG=rig(); FN=paths.font()
M1=json.load(open(W_+'iou_m1.json')) if os.path.exists(W_+'iou_m1.json') else {}
def font(s):
    try: return ImageFont.truetype(FN,s)
    except OSError: return ImageFont.load_default(s)
def pil(a): return Image.fromarray(a[...,:3][...,::-1].copy())
def lab(im,t,s=17):
    """caption strip above the picture, so it never covers a head"""
    C=Image.new('RGB',(im.width,im.height+s+11),(20,22,24)); C.paste(im,(0,s+11)); ImageDraw.Draw(C).text((6,4),t,fill=(240,240,235),font=font(s)); return C
def grid(rows,path,gap=4):
    W=max(sum(i.width+gap for i in r) for r in rows); H=sum(max(i.height for i in r)+gap for r in rows); C=Image.new('RGB',(W,H),(20,22,24)); y=0
    for r in rows:
        x=0
        for i in r: C.paste(i,(x,y)); x+=i.width+gap
        y+=max(i.height for i in r)+gap
    C.save(path,quality=90); print(path,C.size)
def fitobj(k):
    f=Fit(SP[k],GAL if k[0]=='g' else SIG0); f.x[:6]=FT[k]['cam']; f.D=FT[k]['dist']; return f
def shot(k,tag='',mark=None,**kw):
    f=fitobj(k); X=RIGG.pose(FT[k]['pose'],True)[0]; j=f.job('S'+k+tag,X,mark,**kw); return j,X
BG=np.array([150,140,130])
def clay(p): a=cv2.imread(p,-1); al=a[...,3:]/255.; return (a[...,:3]*al+BG*(1-al)).astype(np.uint8),a[...,3]
def comp(keys,out,H=430,cols=1):
    J=[shot(k,samples=14)[0] for k in keys]; VW.render(J,'S'+keys[0]); R=[]
    for k,j in zip(keys,J):
        sp=SP[k]; ph=cv2.imread(paths.photo(sp['photo'])); cl,al=clay(j['out']); mask=cv2.imread(paths.mask(k),0); ov=(ph*.8).astype(np.uint8); lw=max(2,int(sp['h']/330)); cs,_=cv2.findContours((mask>127).astype(np.uint8),0,1); cv2.drawContours(ov,cs,-1,(80,255,80),lw); cs,_=cv2.findContours((al>127).astype(np.uint8),0,1); cv2.drawContours(ov,cs,-1,(255,60,255),lw)
        for p in sp.get('ignore',[]): cv2.polylines(ov,[np.array(p,np.int32)],True,(0,200,255),1)
        x0,y0,x1,y1=sp['crop']; I=[]
        for a,t in((ph,k),(cl,'clay, same camera'),(ov,f'overlap {FT[k]["iou"]:.2f}'+(f'   (blockout {M1[k]:.2f})' if k in M1 else ''))): q=pil(a[y0:y1,x0:x1]); q=q.resize((int(q.width*H/q.height),H),3); I.append(lab(q,t))
        R.append(I)
    if cols>1: R=[sum(R[i:i+cols],[]) for i in range(0,len(R),cols)]
    grid(R,out)
def m_photos(): comp(['n618','n151','n569','o61'],OUT+'photos_side.jpg',440); comp(['n501','n531','n87','o47'],OUT+'photos_front_rear.jpg',620,2)
def m_gallop(): comp(['g65','g66','g67','g68'],OUT+'gallop_extended.jpg',380); comp(['g69','g70','g71','g72'],OUT+'gallop_gathered.jpg',380)
def collapse(k):
    """skin squeezed below 35 % of rest area, stretched above 260 %, or turned inside out against its bones"""
    X,M=RIGG.pose(FT[k]['pose'],True); sk=F[(F<NS_).all(1)]; cr=lambda X:np.cross(X[sk[:,2]]-X[sk[:,0]],X[sk[:,3]]-X[sk[:,1]]); T=(RIGG.Ws@M.reshape(len(ORDER),16)).reshape(-1,4,4)[:NS_,:3,:3]; n,n0=cr(X),cr(V0); r=np.linalg.norm(n,axis=1)/(np.linalg.norm(n0,axis=1)+1e-12); fl=(n*np.einsum('nij,nj->ni',T[sk].mean(1),n0)).sum(1)<0; ok=~np.isin(TAG[sk[:,0]],['mouth','lidin','earin','lip','lid']); m=((r<.35)|(r>2.6)|fl)&ok; v=np.zeros(len(V0)); v[np.unique(sk[m])]=1; return v,100*m.sum()/ok.sum()
def m_rest():
    ks=['g70','g66','o206','n116','o53']; nm=dict(g70='fully gathered (g70)',g66='fully extended (g66)',o206='sitting (o206)',n116='crouching (n116)',o53='lying (o53)'); J=[];C={}
    for k in ks: v,pc=collapse(k); C[k]=pc; J.append(shot(k,samples=14)[0]); J.append(shot(k,'m',v,samples=14)[0])
    VW.render(J,'Srest'); R=[]; H=430
    for k in ks:
        sp=SP[k]; x0,y0,x1,y1=sp['crop']; I=[]
        for a,t in((cv2.imread(paths.photo(sp['photo'])),nm[k]),(clay(W_+f'fx_S{k}.png')[0],'clay'),(clay(W_+f'fx_S{k}m.png')[0],f'red = collapsed skin, {C[k]:.1f} % of faces')): q=pil(a[y0:y1,x0:x1]); q=q.resize((int(q.width*H/q.height),H),3); I.append(lab(q,t))
        R.append(I)
    grid(R,OUT+'extreme_poses.jpg'); print({k:round(v,2) for k,v in C.items()})
def m_head():
    P_=json.load(open(D+'face_points.json'))['pose']; Mz=D+'mesh2a.npz'
    for out,keys in(('head_sheet_main.jpg',('n614','o270','o46')),('head_sheet_more.jpg',('n403','o207','o11'))):
        J=[]
        for k in keys: J.append(HC.cam(P_[k],HC.CROP[k],W_+f'Sh_{k}.png',jawpose(k),px=1000)[0])
        VW.render(J,'Sh'); R=[]
        for k in keys:
            x0,y0,x1,y1=HC.CROP[k]; cl,al=clay(W_+f'Sh_{k}.png'); ph=cv2.imread(paths.photo(k))[y0:y1,x0:x1]; ph=cv2.resize(ph,(cl.shape[1],cl.shape[0]),interpolation=cv2.INTER_CUBIC); ov=(ph*.85).astype(np.uint8); cs,_=cv2.findContours((al>127).astype(np.uint8),0,1); cv2.drawContours(ov,cs,-1,(255,60,255),3); R.append([lab(pil(q).resize((820,int(820*q.shape[0]/q.shape[1])),3),t) for q,t in((ph,k),(cl,'clay, matched camera'),(ov,'clay outline on the photo'))])
        grid(R,OUT+out)
def jawpose(k):
    a=dict(o270=17,o11=15).get(k,0); p=W_+f'headpose_{k}.npz'; pose={'jaw':a} if a else {}; X=RIGG.pose(pose,True)[0]; np.savez(p,V=X,F=F,mat=Z['mat'],dark=Z['dark']); return p
def vjob(name,npz,view,**kw):
    d,t,ow,w,h=VW.VIEWS[view] if isinstance(view,str) else view; d=np.array(d,float)/np.linalg.norm(d); t=np.array(t,float); return {**dict(npz=npz,out=W_+f'S_{name}.png',w=w,h=h,samples=16,alpha=1,cam=dict(loc=(t+d*5).tolist(),target=t.tolist(),ortho=ow)),**kw}
def posed(name,pose): p=W_+f'S_{name}.npz'; np.savez(p,V=RIGG.pose(pose,True)[0],F=F,mat=Z['mat'],dark=Z['dark']); return p
def m_neutral():
    p=posed('rest',{}); N=['side','front','rear','tq','rtq','top']; J=[vjob('n_'+v,p,v,ground=0.0 if v!='top' else None,alpha=0) for v in N]; VW.render(J,'Sn'); I={v:pil(cv2.imread(j['out'])) for v,j in zip(N,J)}; grid([[I['side'],I['front'],I['rear']],[I['tq'],I['rtq']]],OUT+'neutral_views.jpg')
def m_mouth():
    P_=[('mouth closed',{},'htq'),('panting, jaw 15 deg',{'jaw':15},'htq'),('open, jaw 28 deg',{'jaw':28},'htq'),('jaw 28 deg, front',{'jaw':28},'hfront'),('half blink',{'blinkL':.5,'blinkR':.5},'hfront'),('eyes shut',{'blinkL':1,'blinkR':1},'hfront')]; J=[vjob(f'm{i}',posed(f'm{i}',q),v) for i,(t,q,v) in enumerate(P_)]; VW.render(J,'Sm'); I=[lab(pil(clay(j['out'])[0]),t) for j,(t,_,_) in zip(J,P_)]; grid([I[:3],I[3:]],OUT+'mouth_and_eyelids.jpg')
def m_wire():
    p=posed('rest',{}); V=[('head',((.80,.60,.10),(.575,0,.82),.30,1300,1100)),('headside',((0,1,.02),(.565,0,.82),.30,1300,1100)),('shoulder',((.35,1,.1),(.27,.05,.55),.60,1300,1200)),('hip',((-.35,1,.1),(-.33,.05,.50),.60,1300,1200)),('fpaw',((.75,.65,.35),(.335,.05,.045),.17,1000,800)),('face',((1,.12,.02),(.6,0,.81),.22,1000,800))]; J=[vjob('w_'+n,p,v,wire=1.6) for n,v in V]; VW.render(J,'Sw'); I=[lab(pil(clay(j['out'])[0]),n) for j,(n,_) in zip(J,V)]; grid([I[:2]],OUT+'wire_head.jpg'); grid([I[2:4]],OUT+'wire_shoulder_hip.jpg'); grid([I[4:]],OUT+'wire_paw_face.jpg')
def m_paws():
    ph=cv2.imread(paths.photo('n106'))[865:968,175:535]; ph=cv2.resize(ph,(1520,int(1520*103/360)),interpolation=cv2.INTER_CUBIC); p=posed('rest',{}); fl={'femL':8,'tibL':-112,'metaL':100,'hpawL':-50}
    V=[('front paws, from the front',((1,.12,.22),(.335,.0,.05),.30,1000,560)),('front paw, three-quarter',((.75,.65,.35),(.335,.05,.045),.20,760,560)),('front paw, side',((0,1,.05),(.33,.05,.05),.20,760,560)),('hind paw, three-quarter',((.75,.65,.35),(-.15,.05,.04),.20,760,560)),('front paw, sole',((.15,.12,-1),(.325,.05,.02),.19,760,560))]; J=[vjob(f'p{i}',p,v) for i,(_,v) in enumerate(V)]; VW.render(J,'Sp'); I=[lab(pil(clay(j['out'])[0]),t) for j,(t,_) in zip(J,V)]; grid([[lab(pil(ph),'n106')],I[:2],I[2:]],OUT+'paws.jpg')
if __name__=='__main__':
    a=sys.argv[1].split(','); 
    for n in(['photos','gallop','rest','head','paws','wire','neutral','mouth'] if a==['all'] else a): globals()['m_'+n]()

"""head photo | Cycles at the solved camera. headshots.py out.jpg keys [hair] [samples] [px]"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import headcmp as H,json,cv2,glob,numpy as np
from t2b import run; from shape import hp
P=json.load(open(paths.DATA+'face_points.json'))['pose']; W=H.W
CROP={'n614':(60,60,1000,860),'o207':(100,100,680,620),'o46':(330,90,900,560),'o270':(440,60,960,560),'n403':(60,0,740,560),'o11':(200,60,700,480)}
# light by eye from each photo: key direction in camera axes (right, up, toward the camera)
LIGHT={'n614':dict(keydir=(-.15,1,-.6),key=.9,soft=.6,keycol=(1,.97,.92),sky=.62,skycol=(.76,.86,1.05),ground=(.72,.78,.95),filldir=(0,-.1,1),fill=.9,fillcol=(.85,.92,1.05)),
 'o207':dict(keydir=(-.2,.8,.7),key=.55,soft=.8,keycol=(1,.95,.88),sky=.72,skycol=(.84,.86,.90),ground=(.62,.54,.42),fill=.5,filldir=(0,0,1)),
 'o46':dict(keydir=(-.55,.75,.75),key=2.7,soft=.35,keycol=(1,.93,.82),sky=1.2,skycol=(.80,.87,.95),ground=(.46,.46,.36),fill=.3),
 'o270':dict(keydir=(.55,1,.35),key=3.9,soft=.12,keycol=(1,.90,.78),sky=1.0,skycol=(.90,.90,.92),ground=(.42,.35,.27),fill=.3),
 'n403':dict(keydir=(-.9,.45,.3),key=5.,soft=.03,keycol=(1,.78,.45),sky=.45,skycol=(.75,.65,.5),ground=(.22,.15,.07),fill=.2),
 'o11':dict(keydir=(.35,1,.35),key=4.,soft=.03,keycol=(1,.93,.80),sky=.6,skycol=(.75,.82,.95),ground=(.25,.23,.2),fill=.2)}
ears=lambda a,b=None:(lambda b:{'twistL':a[0],'roll_earL':a[1],'earL':a[2],'twistR':b[0],'roll_earR':-b[1],'earR':b[2]})(b or a)       # (twist about the long axis, roll, pitch) left, right
POSE={'o207':dict(ears((150,-22,-30),(150,-32,-30)),blinkL=.10,blinkR=.10),'o46':dict(ears((30,0,0),(90,-20,0)),blinkL=.14,blinkR=.14),'n614':dict(ears((12,-8,0)),blinkL=.13,blinkR=.13),'o270':dict(ears((60,0,0),(90,30,0)),tz_earL=.014,tz_earR=.006,jaw=11,blinkL=.45,blinkR=.45),'o11':{'jaw':9}}
def jobs(keys,hair,samples,px,tag='hs'):
    J=[]
    for k in keys: j,sc=H.cam(P[k],CROP[k],W+f'{tag}_{k}.png','',px=px); j=dict(w=j['w'],h=j['h'],cam=j['cam'],out=j['out'],samples=samples,hair=hair,threads=4,region=dict(c=list(hp(130,20,0)),r=.23),rad=.085,light=LIGHT[k],pose=POSE.get(k)); J.append(j)
    return J
# ear poses added to the fitted body poses
EARS={'g69':{'belly':1.1},'g70':{'belly':1.1},'o61':{'yaw_neck1':-12,'yaw_neckb':-34,'yaw_head':-21},'n618':dict(ears((40,20,0),(40,20,0)),jaw=16.),'n501':dict(ears((70,60,10),(70,60,10)),tz_earL=.006,tz_earR=.006),'n87':{},'o47':dict(ears((35,20,0),(60,0,0)),yaw_head=46)}          # o47: the fit had left the head turned about 20 degrees too far from the camera
def photo(k,wh): x0,y0,x1,y1=CROP[k]; a=cv2.imread(paths.photo(k))[y0:y1,x0:x1]; return cv2.resize(a,wh,interpolation=cv2.INTER_CUBIC if wh[0]>a.shape[1] else cv2.INTER_AREA)
def bgcol(ph): b=np.concatenate([ph[:12].reshape(-1,3),ph[:len(ph)//3,-8:].reshape(-1,3)]); return np.median(b,0)
def curve(x,c=1.): 
    """camera-like tone curve on display values: deeper blacks, same mid grey"""
    x=np.clip(x,0,1); p=.42; k=1+.55*c; return np.where(x<p,p*(x/p)**k,1-(1-p)*((1-x)/(1-p))**(1+.25*c))
def over(p,bg,c=1.,lift=0.):
    '''c contrast and lift (haze) of the photo's own grading'''
    a=cv2.imread(p,-1).astype(float); al=a[...,3:]/255; return ((lift+(1-lift)*curve(a[...,:3]/255,c))*255*al+bg*(1-al)).astype(np.uint8)
if __name__=='__main__':
    keys=sys.argv[2].split(','); hair=int(sys.argv[3]) if len(sys.argv)>3 else 450000; sm=int(sys.argv[4]) if len(sys.argv)>4 else 40; px=int(sys.argv[5]) if len(sys.argv)>5 else 700; J=jobs(keys,hair,sm,px); run(J,1,'hs'); R=[]
    for k,j in zip(keys,J): ph=photo(k,(j['w'],j['h'])); R.append(np.concatenate([ph,over(j['out'],bgcol(ph))],1))
    w=max(r.shape[1] for r in R); cv2.imwrite(sys.argv[1],np.concatenate([np.pad(r,((0,4),(0,w-r.shape[1]),(0,0))) for r in R]),[1,92])

"""Multi-view fit of symmetric face landmarks from six photos (weak perspective, one mean face). Gauge: o11 head pixels (s behind nose tip, h up, y left)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import numpy as np, json
from scipy.optimize import least_squares
def cv(c,sc,pts,ox=0): return {k:(c[0]+(x-ox)/sc,c[1]+y/sc) for k,(x,y) in pts.items()}
OBS={'n614':cv((60,60),1000/940,dict(inR=(462,350),outR=(345,322),inL=(670,350),outL=(768,318),ncR=(512,545),ncL=(668,548),nb=(590,632),mo=(590,692))),
 'n403':cv((60,0),1000/680,dict(inR=(1296,350),outR=(1175,300),inL=(1550,362),outL=(1678,312),ncR=(1310,592),ncL=(1497,605),nb=(1400,700),mo=(1400,742)),1004),
 'o207':cv((100,100),1000/580,dict(inR=(412,385),outR=(292,352),inL=(657,378),outL=(775,335),ncR=(458,628),ncL=(628,628),nb=(545,712),mo=(545,762))),
 'o46':cv((330,90),1000/570,dict(inR=(1196,380),outR=(1125,318),inL=(1393,395),outL=(1540,340),ncR=(1153,590),ncL=(1327,597),nb=(1240,665),mo=(1243,710)),1004),
 'o11':dict(inR=(545,192),outR=(512,187),ncR=(608,262),nb=(622,285),nt=(642,258),fh=(592,170),cr=(450,108)),
 'o270':dict(inR=(785,282),outR=(742,277),ncR=(847,388),nb=(870,418),nt=(905,385),fh=(847,262),cr=(700,155))}
INIT=dict(yaw=dict(n614=0,n403=0,o207=0,o46=35,o11=-90,o270=-80),pitch=dict(o207=-10,n403=-10,o270=-20))
P0=dict(inn=(95,64,36),out=(128,84,76),nc=(28,2,27),nb=(18,-24,0),mo=(21,-46,0),nt=(0,4,0))
def pts3(v): a=dict(inn=v[0:3],out=v[3:6],nc=v[6:9],nb=(v[9],v[10],0),mo=(v[11],v[12],0),nt=(v[13],v[14],0)); D={}; 
def D3(v):
    a=dict(inn=v[0:3],out=v[3:6],nc=v[6:9]); D={'nb':np.array([v[9],v[10],0]),'mo':np.array([v[11],v[12],0]),'nt':np.array([v[13],v[14],0]),'fh':np.array([48.,92,0]),'cr':np.array([190.,154,0])}
    for k,q in (('in','inn'),('out','out'),('nc','nc')): D[k+'L']=np.array(a[q]); D[k+'R']=np.array(a[q])*[1,1,-1]
    return D
def proj(Q,p):
    """Q (N,3) head px -> image; p = yaw,pitch,roll (deg), log scale, tx, ty. yaw>0 turns the nose to image left for a frontal view"""
    y,t,r=np.radians(p[:3]); X=np.stack([-Q[:,0],Q[:,2],Q[:,1]],-1)   # fwd,left,up
    c,s=np.cos(y),np.sin(y); X=np.stack([X[:,0]*c+X[:,1]*s,-X[:,0]*s+X[:,1]*c,X[:,2]],-1); c,s=np.cos(t),np.sin(t); X=np.stack([X[:,0]*c-X[:,2]*s,X[:,1],X[:,0]*s+X[:,2]*c],-1)
    c,s=np.cos(r),np.sin(r); u=X[:,1]*c-X[:,2]*s; w=X[:,1]*s+X[:,2]*c; e=np.exp(p[3]); return np.stack([p[4]+e*u,p[5]-e*w],-1)
def solve():
    K_=list(OBS); v0=np.r_[P0['inn'],P0['out'],P0['nc'],P0['nb'][:2],P0['mo'][:2],P0['nt'][:2]].astype(float); x=[v0]
    for k in K_: O=np.array(list(OBS[k].values())); x.append(np.array([INIT['yaw'].get(k,0),INIT['pitch'].get(k,0),0,np.log(1.3),O[:,0].mean(),O[:,1].mean()]))
    x=np.concatenate(x)
    def res(x,full=False):
        D=D3(x[:15]); R=[]; out={}
        for i,k in enumerate(K_):
            p=x[15+6*i:21+6*i]; n=list(OBS[k]); e=(proj(np.array([D[q] for q in n]),p)-np.array([OBS[k][q] for q in n]))/np.exp(p[3]); out[k]=dict(zip(n,e.round(1).tolist())); R.append(e.ravel())
        # gauge from o11: scale 1, nose tip at origin; weak prior on the drawn values
        R.append(np.array([x[15+6*4+3]*300,x[13]*3,x[14]*1-4,(x[15+6*4]+90)*.5,x[15+6*4+1]*2.,x[15+6*4+2]*2.])); R.append((x[:15]-v0)*np.array([.3,.3,.02,.3,.3,.02,.3,.3,.02,.4,.4,.4,.4,1,1])); R.append(np.array([x[15+6*i+1]*.04 for i in range(4)])); return out if full else np.concatenate(R)
    s=least_squares(res,x,loss='soft_l1',f_scale=4,x_scale='jac'); return s.x,res(s.x,True),K_
if __name__=='__main__':
    x,e,K_=solve(); D=D3(x[:15]); print({k:v.round(1).tolist() for k,v in D.items() if k[-1]!='R'})
    for i,k in enumerate(K_): print(k,x[15+6*i:21+6*i].round(2).tolist(),e[k])
    json.dump(dict(points={k:v.tolist() for k,v in D.items()},pose={k:x[15+6*i:21+6*i].tolist() for i,k in enumerate(K_)}),open(paths.DATA+'face_points.json','w'))

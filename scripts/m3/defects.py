"""photo | web of three poses that used to fold badly: crouch elbow (n116), neck twist (o61), gap between thigh and belly (g69, g70). defects.py out.jpg"""
import sys; from preview import *; import sheets2b as S2
SH=BS.SH
def pic(k,box,H=460):
    j=BS.job(k,0,0,H,'df',box=box); d={a:v for a,v in j.items() if a in('w','h','cam','light')}; d.update(dpr=1,skin=skin(j['pose']),out=W+f'df_{k}_{box[0]}.png'); return d
BX={'n116':None,'o61':None,'g69':None,'g70':None}
if __name__=='__main__':
    R=[];J=[];K=[]
    for k in BX: j=pic(k,BX[k] or BS.crop(k)); J.append(j); K.append(k)
    web(J)
    for k,j in zip(K,J): ph=BS.photo(k,(j['w'],j['h']),BX[k]); bg=np.array([150,160,152.]); a=cv2.imread(j['out'],-1).astype(float); al=a[...,3:]/255; R.append(np.concatenate([ph,(a[...,:3]*al+bg*(1-al)).astype(np.uint8)],1))
    w=max(r.shape[1] for r in R); cv2.imwrite(sys.argv[1],np.concatenate([np.pad(r,((0,4),(0,w-r.shape[1]),(0,0))) for r in R]),[1,88])

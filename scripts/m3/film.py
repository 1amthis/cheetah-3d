"""film of a clip from the web version: side view left, three-quarter front view right. film.py clip out.mp4 [loops]. A change of gait is shown between pieces of its two gaits."""
import sys; from preview import *
def film_clip(c,out,loops=3,w=760,h=470,sw=2.2,tg=(-.17,0,.42),tq=1.75,q='',views=('side','tq'),dpr=1):
    F=c['frames']; n=len(F); D=dict(side=side(sw,tg,s=-1,el=4),tq=side(tq,(-.02,0,.40),s=-1,az=52,el=10),left=side(sw,tg,s=1,el=4),front=side(1.35,(0,0,.40),s=-1,az=86,el=6)); C=[D[v] for v in views]; ims=[shoot(F,f"fl_{c['name']}{k}",cam,w,h,dpr,q=q) for k,cam in enumerate(C)]; L=loops if c.get('loop') else 1; trav=np.concatenate([[0],np.cumsum(c['v'][:-1])/c['fps']]) if 'v' in c else np.arange(n)*c.get('speed',0)/c['fps']; tot=trav[-1]+(c.get('speed',0) if 'v' not in c else c['v'][-1])/c['fps']; O=[]
    for l in range(L):
        for i in range(n): O.append(np.concatenate([comp(ims[k][i],C[k],w,h,trav[i]+l*tot,pose=F[i]) for k in range(len(C))],1))
    if c.get('slow'): O+=[a for a in O[:n] for _ in range(c['slow'])]
    if not c.get('loop'): O=[O[0]]*int(.4*c['fps'])+O+[O[-1]]*int(.5*c['fps'])
    film(O,out,c['fps']); return O
if __name__=='__main__':
    import clips; c=clips.get(sys.argv[1])
    if 'start' in c: import trans; c=trans.joined(sys.argv[1],.8,.8); c['slow']=3 if 'gallop' in sys.argv[1] else 0      # a change of gait is shown with the gaits before and after it
    k=max(1,round(c['fps']/60))                                            # films run at 60 pictures a second at most
    if k>1: c=dict(c,frames=c['frames'][::k],fps=c['fps']/k,**({'x':c['x'][::k],'v':c['v'][::k]} if 'v' in c else {}))
    film_clip(c,sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 3)

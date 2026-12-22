"""Gait strips (frames ordered by stride phase, loaded feet listed) and footfall diagram. Study sheets only: the video frames are third-party footage."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=paths.REFS+'got10k/GOT-10k_Train_'; O=paths.OUT+'m1/'; D=paths.DATA
F=lambda n,b=0:ImageFont.truetype(paths.font(b),n)
def strip(out,title,sub,seq,frames,phase,loaded,cols,cell,pad=(1.04,1.08),wh=None,anchor='c'):
    G=np.loadtxt(paths.photo(R+seq+'/groundtruth.txt'),delimiter=','); W=max(G[i-1][2] for i in frames)*pad[0]; H=max(G[i-1][3] for i in frames)*pad[1]
    if wh: W,H=wh
    ch=int(cell*H/W); rows=(len(frames)+cols-1)//cols; cap=20; S=Image.new('RGB',(cols*(cell+4),62+rows*(ch+cap+4)),(24,24,24)); q=ImageDraw.Draw(S); q.text((8,6),title,fill=(255,255,255),font=F(20)); q.text((8,34),sub,fill=(190,190,190),font=F(14))
    for k,i in enumerate(frames):
        x,y,w,h=G[i-1]; cx,cy=x+w/2,y+h/2; im=Image.open(f'{R}{seq}/{i:08d}.jpg').convert('RGB'); bg=Image.new('RGB',(int(W),int(H)),(70,70,70)); x0,y0=int(cx-W/2),int(cy-H/2); bx=(max(0,x0),max(0,y0),min(im.width,x0+int(W)),min(im.height,y0+int(H))); bg.paste(im.crop(bx),(bx[0]-x0,bx[1]-y0)); X,Y=(k%cols)*(cell+4),62+(k//cols)*(ch+cap+4); S.paste(bg.resize((cell,ch),3),(X,Y))
        t=[]; 
        if phase: t.append('%.2f'%phase(i))
        t.append(f'f{i}'); 
        if loaded: t.append('down: '+(' '.join(loaded(phase(i))) or 'none (airborne)'))
        q.text((X+3,Y+ch+2),'   '.join(t),fill=(255,230,120) if loaded and not loaded(phase(i)) else (220,220,220),font=F(13))
    S.save(O+out,quality=88); print(out,S.size)
def down(iv): return lambda p:[k for k,(a,b) in iv.items() if any(a<=p+z<b for z in(-1,0,1))]
E=json.load(open(D+'walk696_events.json')); T=17.5; f0=46.7
walk={'LH':(0,.79),'LF':(.21,.94),'RH':(.50,1.25),'RF':(.71,1.46)}
C=json.load(open(D+'gallop697.json'))['contacts']; g7={k[3:5]:tuple(v) for k,v in C['seq697'].items()}; g3={{'H1':'1st hind','H2':'2nd hind','F1':'1st fore','F2':'2nd fore'}[k]:tuple(v) for k,v in C['seq693'].items()}
strip('gait_walk_696.jpg','Walk, one full stride, side-on, nothing in the mouth','GOT-10k 000696 (youtu.be/DSNsAbpB5wc, 2:55). Phase 0 = left hind touches down; near side = right. Head-low prowl; playback speed unknown.','000696',list(range(47,65)),lambda i:((i-f0)/T)%1,down(walk),6,330)
fr=[i for i in range(65,100) if i not in(72,73,74,75,76,77,78)]; p7=lambda i:((i-66.1)/7.55)%1; fr.sort(key=p7)
strip('gait_gallop_697.jpg','Full-speed gallop, slow motion, four strides interleaved by phase','GOT-10k 000697 (youtu.be/DSNsAbpB5wc, 5:44). Phase 0 = extended flight; near side = left. Order: RH, LH, extended flight, LF, RF, gathered flight = rotary.','000697',fr,p7,down(g7),6,330)
fr=list(range(7,49)); p3=lambda i:((i-7.2)/11.83)%1; fr.sort(key=p3)
strip('gait_gallop_693.jpg','Gallop, slow motion, second clip, 3.5 strides interleaved by phase','GOT-10k 000693 (youtu.be/wH9Ngs19FG8, 0:29). Shows the whole tail and the far limbs. Phase 0 = extended flight.','000693',fr,p3,down(g3),6,330)
strip('gait_stalk_to_sprint_695.jpg','Stalk, trot-up and sprint, real time, 0.1 s between frames','GOT-10k 000695 (youtu.be/902YSFKc6V0, 0:17). Crouch f1-6, launch f7-12, gallop from f13; extended pose returns about every 3 frames (0.30 s).','000695',list(range(1,43)),None,None,7,280)
# footfall diagram
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#191919'})
P=[('Walk, clip 696: all four feet visible',[('LH','h',0,.79),('LF','f',.21,.73),('RH','h',.50,.75),('RF','f',.71,.75)],'stride phase (0 = left hind touches down)'),
 ('Walk, clip 688: carrying a fawn, right fore hidden',[('LH','h',0,.77),('LF','f',.19,.72),('RH','h',.54,.76),('RF (hidden)',None,0,0)],'stride phase (0 = left hind touches down)'),
 ('Gallop, clip 697',[('RH','h',*(lambda a:(a[0],a[1]-a[0]))(g7['RH'])),('LH','h',*(lambda a:(a[0],a[1]-a[0]))(g7['LH'])),('LF','f',*(lambda a:(a[0],a[1]-a[0]))(g7['LF'])),('RF','f',*(lambda a:(a[0],a[1]-a[0]))(g7['RF']))],'stride phase (0 = extended flight)'),
 ('Gallop, clip 693',[(k,'h' if 'hind' in k else 'f',a,b-a) for k,(a,b) in sorted(g3.items(),key=lambda t:-('hind' in t[0]))],'stride phase (0 = extended flight)')]
fig,ax=plt.subplots(2,2,figsize=(13,5.4),dpi=130); col={'h':'#257de0','f':'#f47230'}
for a,(t,L,xl) in zip(ax.flat,P):
    for r,(n,c,s,d) in enumerate(L):
        if c is None: a.text(.5,r,'not visible',ha='center',va='center',color='#666666'); continue
        for z in(-1,0,1):
            l,h=max(0,s+z),min(1,s+z+d)
            if h>l: a.barh(r,h-l,left=l,height=.5,color=col[c],lw=0)
        a.text(1.015,r,f'{d:.2f}',va='center',color='#191919')
    if 'Gallop' in t:
        I=[(x[2],x[2]+x[3]) for x in L]; g=np.linspace(0,1,2001); air=np.array([not any(q<=x+z<w for q,w in I for z in(-1,0,1)) for x in g]); e=np.flatnonzero(np.diff(np.r_[0,air,0].astype(int)))
        for u,v in zip(e[::2],e[1::2]): 
            v=min(v,2000); a.axvspan(g[u],g[v],color='#efefef',lw=0,zorder=0)
            if g[v]-g[u]>.05: a.text((g[u]+g[v])/2,-.72,'flight',ha='center',va='center',color='#666666',fontsize=9)
    a.set(xlim=(0,1),ylim=(3.6,-1),yticks=range(4),yticklabels=[x[0] for x in L],xlabel=xl); a.set_title(t,loc='left',fontsize=11); a.text(1.015,-.72,'duty',color='#666666',va='center',fontsize=9)
    for s in('top','right','left'): a.spines[s].set_visible(False)
    a.spines['bottom'].set_color('#cccccc'); a.tick_params(length=0)
fig.legend([plt.Rectangle((0,0),1,1,color=col[k]) for k in 'hf'],['hind foot on the ground','fore foot on the ground'],loc='upper right',frameon=False,ncol=2,bbox_to_anchor=(.985,.995)); fig.suptitle('Footfalls read from video frames (±0.03 walk, ±0.04 gallop, fraction of a stride)',x=.012,ha='left',fontsize=13); fig.tight_layout(rect=(0,0,1,.965),w_pad=3); fig.savefig(O+'gait_footfall_diagram.png'); print('diagram')

"""photo and frame specs for fit2: joints digitised by hand, cameras, ignore polygons (occluders, motion blur, grass over the feet). -> data/fit_specs2.json"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import json
from PIL import Image
D=paths.DATA
A=json.load(open(D+'fit3d_photos.json')); B=json.load(open(D+'photo_poses.json')); G=json.load(open(D+'gallop697.json')); L=json.load(open(D+'side_landmarks.json')); O={}
def box(x0,y0,x1,y1): return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
MAP={'fem':('hip','stifle'),'tib':(None,'hock'),'meta':(None,'mtp'),'hpaw':(None,'htoe'),'scap':('scap','shoulder'),'arm':(None,'elbow'),'fore':(None,'carpus'),'carp':(None,'mcp'),'fpaw':(None,'ftoe')}
for k in('n618','n151','n569','o61'):
    b=B[k]; pts={}
    for s,(p,q) in b['seg'].items():
        if s[:-1] in MAP and s[-1] in 'LR':
            for n,v in zip(MAP[s[:-1]],(p,q)):
                if n: pts[n+s[-1]]=[*v,.6 if n in('hip','scap','shoulder') else 1]
        elif s=='head': pts['nose']=q
        elif s[:4]=='tail': pts[{'tail0':'tail1','tail1':'tail2','tail2':'tail3','tail3':'tail4','tail4':'tip'}[s]]=q
    if k in L:
        l=L[k]; pts.update({a:l[b] for a,b in (('nose','N'),('occ','O'),('withers','W'),('croup','R'),('tail0','T')) if b in l})
    if k=='n618': pts['tip']=[976,440]; pts['tail2']=[838,385]
    O[k]=dict(photo=b['photo'],az=-90 if b['face']==1 else 90,el=2,azs=9,els=3,scale=1/b['k'],ss=.15,dist=16,pts=pts,crop=b['crop'])
for k in('n501','n87','n531','o47'): O[k]={q:v for q,v in A[k].items() if q not in('noground',)}
O['n531'].update(ss=.2,azs=6,ds=.35,dist=9,el=5,els=2,fix={'carpL':-45,'fpawL':-15,'armL':-5,'foreL':20,'armR':15,'foreR':10},sig={'tl0':8,'tl1':8,'tl2':8,'tl3':8,'tl4':8,'yaw_tl0':4,'yaw_tl1':4}); q=O['n531']['pts']; [q.pop(a,None) for a in('mcpL',)]; q.update(carpusR=[312,800],mcpR=[322,900],ftoeR=[322,945],carpusL=[374,812],mcpL=[364,862,.8],hockR=[266,728,.8],mtpR=[272,808,.8],hockL=[318,722,.3],mtpL=[322,802,.3])
O['n501'].update(ss=.25,dist=7,ds=.3,el=6,ignore=[box(370,605,900,683)]); O['n501']['pts'].update(carpusL=[490,580],mcpL=[458,625],ftoeL=[452,652],carpusR=[552,558],mcpR=[557,608],stifleL=[694,445,.6],hockL=[694,538],mtpL=[688,622],htoeL=[676,648,.6],hockR=[764,502,.8],mtpR=[776,582,.8],htoeR=[772,602,.4])
O['o61']['pts'].update(eyeR=[721,188],eyeL=[755,189],nose=[750,219],earR=[666,157]); O['o61']['fix']={'belly':.7,'jaw':12,'yaw_head':-20,'yaw_neckb':-15}; O['n569']['pts'].update(eyeR=[829,222],nose=[849,243]); O['n569']['fix']={'belly':.7,'jaw':14}; O['n618']['fix']={'jaw':10}; O['n501']['fix']={'jaw':10}
O['n87'].update(ds=.4); O['o47'].update(ds=.4)
IG={'g65':[box(1560,705,1920,960),box(930,728,1160,900)],'g66':[box(950,690,1020,820),box(1800,640,1920,900)],'g67':[box(890,700,960,800)],'g69':[box(1230,685,1480,960)],'g70':[box(1360,612,1580,780),box(1240,690,1420,900)],'g71':[box(740,545,1290,960),box(1260,640,1410,820),box(1430,600,1580,860)],'g72':[box(1030,520,1450,800),box(1400,640,1530,900),box(1040,465,1140,570)]}
for f in range(65,73): O[f'g{f}']=dict(photo=f'got10k/GOT-10k_Train_000697/{f:08d}.jpg',az=float(__import__('os').environ.get('GAZ','86')),el=0,azs=1.5,els=1.5,scale=690,ss=.04,dist=60,ros=1.5,ds=.05,px_sigma=9,pts=G[str(f)]['pts'],crop=[740,330,1920,960],ignore=IG.get(f'g{f}',[]))
# rest poses used as extreme-pose tests
ph=lambda k: paths.photo(k)[len(paths.REFS):]
RS={k:30 for k in('pelvis',)}; RS.update({a+s:22 for s in 'LR' for a in('fem','tib','meta','hpaw','arm','fore','carp','fpaw')}); RS.update({'yaw_fem'+s:14 for s in 'LR'}); RS.update({'yaw_arm'+s:12 for s in 'LR'}); RS.update({'lumbar':14,'mid':14,'chest':12})
O['o206']=dict(photo=ph('o206'),az=46,el=4,azs=5,els=4,scale=480,ss=.08,dist=14,ds=.4,crop=[250,40,900,590],sig={**RS,'yaw_tl0':12,'yaw_tl1':12,'tl0':14},fix={'belly':1.7,'pelvis':62,'lumbar':-6,'mid':-6,'chest':4,'neck1':-15,'neckb':-25,'yaw_neckb':-20,'yaw_head':-25,**{a+s:v for s in 'LR' for a,v in dict(scap=-15,arm=-20,fore=-5,carp=-5,fpaw=0,fem=8,tib=-112,meta=100,hpaw=-50).items()},'tl0':-98,'tl1':-45,'tl2':10},
 pts=dict(nose=[411,131],eyeR=[385,105],eyeL=[421,106],earR=[331,94],earL=[428,86],withers=[438,193],elbowR=[336,341],carpusR=[345,455],mcpR=[342,520],ftoeR=[330,532],elbowL=[392,347],carpusL=[380,455],mcpL=[378,520],ftoeL=[377,541],backmid=[506,284],lumtop=[540,353],croup=[563,421,.5],tail0=[578,466,.6],tail1=[631,497,2],tail2=[705,498,2],tail3=[785,489,1.5],tail4=[836,461],tip=[844,421],stifleL=[478,402,1.8],hockL=[569,518],mtpL=[478,523],htoeL=[438,526],mtpR=[444,509],htoeR=[415,508]),ignore=[box(600,440,900,520)])
O['n116']=dict(photo=ph('n116'),az=-86,el=4,azs=3,els=2,scale=560,ss=.05,dist=14,ds=.3,crop=[80,110,920,600],sig=RS,fix={'belly':.8,'pelvis':-30,'lumbar':0,'mid':0,'chest':4,'neck1':-10,'neckb':0,'head':20,**{a+s:v for s in 'LR' for a,v in dict(scap=8,arm=-48,fore=92,carp=-20,fpaw=0,fem=30,tib=-25,meta=40,hpaw=0).items()}},
 pts=dict(nose=[868,498],occ=[800,405,.6],earR=[796,402],eyeR=[838,459],withers=[610,285,.6],croup=[307,156],tail0=[223,200],tail1=[219,279],tail2=[237,363],tail3=[233,438],tail4=[177,480],tip=[112,493],backmid=[507,242],lumtop=[410,186],chestbot=[559,466],waist=[391,396],elbowR=[535,391,.6],carpusR=[596,489],mcpR=[600,517],ftoeR=[612,531],shoulderR=[655,405,.6],stifleR=[363,372],hockR=[265,433],mtpR=[312,507],htoeR=[330,517],hockL=[321,447],mtpL=[377,503],htoeL=[400,512],elbowL=[600,400,.7],carpusL=[655,500,1],mcpL=[668,525,1],ftoeL=[690,540,1]),ignore=[box(370,455,560,540),box(620,470,720,560)])
O['o53']=dict(photo=ph('o53'),az=40,el=4,azs=6,els=2,scale=1200,ss=.3,dist=2.6,ds=.1,crop=[0,100,1024,960],sig={**RS,'yaw_lumbar':12,'yaw_mid':12,'yaw_chest':10},fix={'belly':.8,'pelvis':0,'neck1':10,'jaw':8,'yaw_neckb':-15,'yaw_head':-20,**{a+s:v for s in 'LR' for a,v in dict(scap=0,arm=-25,fore=95,carp=-10,fpaw=0,fem=45,tib=-95,meta=90,hpaw=-40).items()}},
 pts=dict(nose=[427,267],eyeR=[385,211],eyeL=[479,211],earR=[340,174],earL=[565,174],elbowL=[633,514],carpusL=[438,747],mcpL=[396,826],ftoeL=[372,877],elbowR=[447,523,.6],carpusR=[209,649],mcpR=[140,691],ftoeR=[84,728],withers=[596,300,.7],backmid=[791,307],lumtop=[931,304]),ignore=[box(800,480,1024,700)])
for k,v in O.items(): v['w'],v['h']=Image.open(paths.photo(v['photo'])).size
json.dump(O,open(D+'fit_specs2.json','w'),indent=1); print({k:(v['w'],v['h'],len(v['pts'])) for k,v in O.items()})

import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[0])); import paths
import json,math,statistics as st,sys
D=json.load(open(paths.DATA+'side_landmarks.json')); D.pop('_doc')
d=lambda a,b: math.dist(a,b)
rows={}
for k,p in D.items():
    SH=p['FS']-p['W'][1]; TL=abs(p['CF'][0]-p['IS'][0]); r={}
    r['trunk/shoulder_h']=TL/SH; r['croup_h/shoulder_h']=(p['HB'][1]-p['R'][1])/SH
    r['chest_depth/trunk']=(p['CD'][2]-p['CD'][1])/TL; r['waist_depth/trunk']=(p['WD'][2]-p['WD'][1])/TL
    r['waist/chest']=(p['WD'][2]-p['WD'][1])/(p['CD'][2]-p['CD'][1])
    r['withers-tailroot/trunk']=d(p['W'],p['T'])/TL
    if 'N' in p: r['head(nose-occiput)/trunk']=d(p['N'],p['O'])/TL; r['neck(occ-withers)/trunk']=d(p['O'],p['W'])/TL
    if 'tail' in p: r['tail/trunk']=sum(d(a,b) for a,b in zip(p['tail'],p['tail'][1:]))/TL
    if 'WR' in p: r['elbow-carpus/trunk']=d(p['EL'],p['WR'])/TL; r['carpus_h/trunk']=(p['FS']-p['WR'][1])/TL
    r['elbow_h/shoulder_h']=(p['FS']-p['EL'][1])/SH
    r['hock-ball/trunk']=d(p['HK'],p['HB'])/TL; r['hindtoe(ball-tip)/trunk']=d(p['HB'],p['HT'])/TL
    if k in('n151','n618','n96'): r['stifle-hock/trunk']=d(p['ST'],p['HK'])/TL
    rows[k]=r
keys=[]; [keys.append(x) for r in rows.values() for x in r if x not in keys]
print(f"{'ratio':28s}"+''.join(f'{k:>8s}' for k in rows)+f"{'mean':>8s}{'sd':>7s}{'stand':>8s}")
for x in keys:
    v=[r.get(x) for r in rows.values()]; w=[a for a in v if a]; s=[rows[k][x] for k in rows if D[k]['pose']=='stand' and x in rows[k]]
    print(f'{x:28s}'+''.join(f'{a:8.3f}' if a else '       -' for a in v)+f'{st.mean(w):8.3f}{(st.stdev(w) if len(w)>1 else 0):7.3f}{st.mean(s):8.3f}')

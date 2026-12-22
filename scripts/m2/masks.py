"""Outline masks of the reference photos, for fitting poses and for the comparison sheets. Needs the photos and a BiRefNet segmentation model (ONNX, 1024 px) at CHEETAH_WORK/refs/birefnet/model.onnx.
masks.py [key ...] -> CHEETAH_WORK/mask_<key>.png"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1])); import paths
import onnxruntime as ort,numpy as np,cv2,json
SP={k:v['photo'] for k,v in json.load(open(paths.DATA+'fit_specs2.json')).items()}; SP['n106']='n106'; KEYS=sys.argv[1:] or list(SP); IM={k:paths.photo(SP[k]) for k in KEYS}
net=paths.photo('birefnet/model.onnx'); o=ort.SessionOptions(); o.intra_op_num_threads=4; m=ort.InferenceSession(net,o); I=m.get_inputs()[0]
for k in KEYS:
    im=cv2.imread(IM[k]); h,w=im.shape[:2]; x0,y0,x1,y1=(740,330,1920,1000) if k[0]=='g' else (0,0,w,h); q=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
    z=cv2.resize(q,(1024,1024),interpolation=cv2.INTER_AREA if q.shape[0]>1024 else cv2.INTER_LINEAR).astype(np.float32)/255; z=((z-[.485,.456,.406])/[.229,.224,.225]).astype(np.float32).transpose(2,0,1)[None]
    r=m.run(None,{I.name:z})[-1][0,0]; r=1/(1+np.exp(-r)) if r.min()<-.01 or r.max()>1.01 else r; M=np.zeros((h,w),np.float32); M[y0:y1,x0:x1]=cv2.resize(r,(x1-x0,y1-y0)); cv2.imwrite(paths.WORK+f'mask_{k}.png',(M*255).astype(np.uint8)); print(k,int((M>.5).sum()),'px')

"""Where everything is. The project root is worked out from this file, so the folder can be put anywhere.

One environment variable, CHEETAH_WORK, names the folder for scratch files (default: work/ in the project).
Reference photos and video frames are not part of the project. The scripts that compare with them look in CHEETAH_WORK/refs:
  refs/inat_large/<key>_<photo id>.jpg            still photos, keys and photo ids in data/photo_credits.json
  refs/got10k/GOT-10k_Train_<clip>/<frame>.jpg    video frames
  refs/sit/a1.png ... a8.png                      frames of the sitting cheetah
Building, exporting and viewing the model needs none of them."""
import os,sys,glob
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'
SCRIPTS=ROOT+'scripts/'; DATA=ROOT+'data/'; TEX=ROOT+'tex/'; WEB=ROOT+'web/'; OUT=ROOT+'out/'
WORK=os.path.join(os.path.abspath(os.environ.get('CHEETAH_WORK') or ROOT+'work'),''); REFS=WORK+'refs/'
for d in(WORK,DATA+'clips/',TEX,OUT): os.makedirs(d,exist_ok=True)
for d in('m3','m2b','m2',''):
    d=os.path.join(SCRIPTS,d).rstrip('/')
    if d not in sys.path: sys.path.insert(0,d)
def photo(name):
    """path of a reference photo or frame: a key such as 'n618', or a path inside refs/. Stops with one clear line if it is not there."""
    p=name if os.path.isabs(name) else REFS+name if '/' in name else (sorted(glob.glob(REFS+f'inat_large/{name}_*')) or [REFS+f'inat_large/{name}_*.jpg'])[0]
    if not os.path.exists(p): sys.exit(f'Reference photo missing: {p}\nReference photos and video frames are not part of this project. BUILD.md lists the steps that work without them; paths.py says where they go.')
    return p
def mask(name):
    """path of the outline mask of a reference photo (made by m2/masks.py from the photo)"""
    p=WORK+f'mask_{name}.png'
    if not os.path.exists(p): sys.exit(f'Outline mask missing: {p}\nMake it with scripts/m2/masks.py. BUILD.md lists the steps that need no reference photo.')
    return p
def font(bold=False):
    import matplotlib; return os.path.join(matplotlib.get_data_path(),'fonts','ttf','DejaVuSans%s.ttf'%('-Bold' if bold else ''))

"""usage: render_clay.py jobs.json ; each job {npz,out,w,h,cam:{type,loc,target,ortho|lens},samples,mirror}"""
import bpy,json,sys,numpy as np,math
from mathutils import Vector
def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; s.cycles.device='CPU'; s.cycles.use_denoising=True; s.render.threads_mode='FIXED'; s.render.threads=3
    s.view_settings.view_transform='Standard'
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.62,.68,.76,1); w.node_tree.nodes['Background'].inputs[1].default_value=.55
    l=bpy.data.lights.new('sun','SUN'); l.energy=3.0; l.angle=.08; o=bpy.data.objects.new('sun',l); o.rotation_euler=(math.radians(38),math.radians(12),math.radians(20)); s.collection.objects.link(o)
    return s
def mat(n,c,r=.8):
    m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*c,1); b.inputs['Roughness'].default_value=r; return m
def run(j):
    s=scene(); z=np.load(j['npz']); V=z['V'].copy(); T=z['T']
    me=bpy.data.meshes.new('c'); me.from_pydata(V.tolist(),[],T.tolist()); me.polygons.foreach_set('use_smooth',[True]*len(me.polygons)); o=bpy.data.objects.new('c',me); s.collection.objects.link(o); me.materials.append(mat('clay',(.62,.47,.32)))
    sm=o.modifiers.new('s','SMOOTH'); sm.factor=.5; sm.iterations=j.get('smooth',4)
    g=bpy.data.meshes.new('g'); q=60; gz=j.get('ground',0.0); g.from_pydata([(-q,-q,gz),(q,-q,gz),(q,q,gz),(-q,q,gz)],[],[(0,1,2,3)]); go=bpy.data.objects.new('g',g); s.collection.objects.link(go); g.materials.append(mat('gr',(.33,.33,.30)))
    if j.get('noground'): go.hide_render=True
    c=j['cam']; cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co
    co.location=c['loc']; d=Vector(c['target'])-Vector(c['loc']); co.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
    if 'roll' in c: co.rotation_euler.rotate_axis('Z',math.radians(c['roll']))
    if 'ortho' in c: cd.type='ORTHO'; cd.ortho_scale=c['ortho']
    else: cd.lens=c['lens']
    cd.shift_x=c.get('sx',0); cd.shift_y=c.get('sy',0)
    s.render.resolution_x=j['w']; s.render.resolution_y=j['h']; s.cycles.samples=j.get('samples',16); s.render.filepath=j['out']; s.render.image_settings.file_format='PNG'; bpy.ops.render.render(write_still=True)
for j in json.load(open(sys.argv[1])): run(j)

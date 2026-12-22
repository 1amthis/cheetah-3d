"""render2.py jobs.json : clay renders. job {npz(V,F or T,[mat]),out,w,h,cam{loc,target,ortho|lens,sx,sy,roll},[ground],[samples],[wire],[sun:[rx,ry,rz]],[key]}
Several jobs reuse one scene; F may hold quads (last index -1 for a triangle). mat: 0 clay 1 eye 2 claw 3 tooth 4 tongue/gum 5 mark"""
import bpy,json,sys,math,numpy as np
from mathutils import Vector
COL=[((.50,.40,.31),.75),((.05,.03,.02),.08),((.08,.07,.06),.35),((.80,.76,.66),.3),((.55,.22,.20),.4),((.80,.10,.05),.6),((.30,.13,.04),.08),((.42,.36,.28),.35)]
def run(j):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; s.cycles.device='CPU'; s.cycles.use_denoising=True; s.render.threads_mode='FIXED'; s.render.threads=j.get('threads',2); s.view_settings.view_transform='Standard'
    w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; b=w.node_tree.nodes['Background']; b.inputs[0].default_value=(.60,.66,.74,1); b.inputs[1].default_value=j.get('sky',.42)
    vd=(Vector(j['cam']['loc'])-Vector(j['cam']['target'])).normalized(); up=Vector((0,0,1)); rt=up.cross(vd); rt=rt.normalized() if rt.length>.05 else Vector((0,1,0)); uu=vd.cross(rt)
    for e,k,a in((3.0,j.get('key',(-.75,.85,.62)),.10),(.7,j.get('fill',(.9,.1,.5)),.6)):
        l=bpy.data.lights.new('sun','SUN'); l.energy=e; l.angle=a; o=bpy.data.objects.new('sun',l); o.rotation_euler=(rt*k[0]+uu*k[1]+vd*k[2]).to_track_quat('Z','Y').to_euler(); s.collection.objects.link(o)
    z=np.load(j['npz']); V=z['V']; F=z['F'] if 'F' in z else z['T']; me=bpy.data.meshes.new('c'); fl=[tuple(int(k) for k in f if k>=0) for f in F]; me.from_pydata(V.tolist(),[],fl); me.polygons.foreach_set('use_smooth',[True]*len(fl))
    for i,(c,r) in enumerate(COL):
        m=bpy.data.materials.new(f'm{i}'); m.use_nodes=True; nt=m.node_tree; p=nt.nodes['Principled BSDF']; p.inputs['Base Color'].default_value=(*c,1); p.inputs['Roughness'].default_value=r
        if i in(0,6) and 'dark' in z and not j.get('wire'):
            at=nt.nodes.new('ShaderNodeAttribute'); at.attribute_name='dark'; mx=nt.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; cl=nt.nodes.new('ShaderNodeClamp'); nt.links.new(at.outputs['Fac'],cl.inputs[0]); nt.links.new(cl.outputs[0],mx.inputs[0]); mx.inputs[6].default_value=(*c,1); mx.inputs[7].default_value=(.045,.04,.04,1); nt.links.new(mx.outputs[2],p.inputs['Base Color'])
        me.materials.append(m)
    if 'dark' in z: me.attributes.new('dark','FLOAT','POINT').data.foreach_set('value',z['dark'].astype(np.float32))
    if 'mat' in z: me.polygons.foreach_set('material_index',z['mat'].astype(np.int32))
    o=bpy.data.objects.new('c',me); s.collection.objects.link(o)
    if j.get('sub'): m_=o.modifiers.new('s','SUBSURF'); m_.levels=m_.render_levels=j['sub']
    if j.get('wire'):
        # real mesh edges (quads), not the renderer's triangles: a thin wireframe copy of the skin
        fs=[f for f,m in zip(fl,z['mat'] if 'mat' in z else [0]*len(fl)) if m in(0,2)]; mw=bpy.data.meshes.new('w'); mw.from_pydata(V.tolist(),[],fs); ow=bpy.data.objects.new('w',mw); s.collection.objects.link(ow); m=bpy.data.materials.new('w'); m.use_nodes=True; p=m.node_tree.nodes['Principled BSDF']; p.inputs['Base Color'].default_value=(.01,.01,.02,1); p.inputs['Roughness'].default_value=1; mw.materials.append(m)
        md=ow.modifiers.new('w','WIREFRAME'); md.thickness=j['wire']*j['cam']['ortho']/j['w']; md.use_replace=True; md.use_even_offset=False; md.offset=0.
    if j.get('ground') is not None:
        g=bpy.data.meshes.new('g'); q=60; gz=j['ground']; g.from_pydata([(-q,-q,gz),(q,-q,gz),(q,q,gz),(-q,q,gz)],[],[(0,1,2,3)]); go=bpy.data.objects.new('g',g); s.collection.objects.link(go); m=bpy.data.materials.new('gr'); m.use_nodes=True; m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.30,.30,.28,1); g.materials.append(m)
    c=j['cam']; cd=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cd); s.collection.objects.link(co); s.camera=co; cd.clip_start=.01; cd.clip_end=500
    co.location=c['loc']; d=Vector(c['target'])-Vector(c['loc']); co.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
    if 'R' in c: from mathutils import Matrix; co.matrix_world=Matrix.Translation(c['loc'])@Matrix([list(r) for r in c['R']]).to_4x4()
    if 'roll' in c: co.rotation_euler.rotate_axis('Z',math.radians(c['roll']))
    if 'ortho' in c: cd.type='ORTHO'; cd.ortho_scale=c['ortho']
    else: cd.lens=c['lens']
    cd.shift_x=c.get('sx',0); cd.shift_y=c.get('sy',0)
    s.render.resolution_x=j['w']; s.render.resolution_y=j['h']; s.cycles.samples=j.get('samples',16); s.render.filepath=j['out']; s.render.image_settings.file_format='PNG'; s.render.film_transparent=bool(j.get('alpha')); s.render.image_settings.color_mode='RGBA' if j.get('alpha') else 'RGB'; bpy.ops.render.render(write_still=True)
J=json.load(open(sys.argv[1])); k,n=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (0,1)
for i,j in enumerate(J):
    if i%n==k: run(j)

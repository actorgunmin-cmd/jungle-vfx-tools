"""The Lamplighter / full 3D airborne brig. Blender 5.2. Camera sees -Y broadside."""
from pathlib import Path
import sys,os,random,math,time,bpy,numpy as np
from mathutils import Vector as V, Matrix as M, Quaternion as Q
from math import pi,cos,sin,sqrt,exp,atan2,radians as rad
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
started_at=time.time()
rng=random.Random(4232)
U=rng.uniform
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.fps=24;sc.frame_start=1;sc.frame_end=360
sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=8;sc.cycles.use_denoising=True;sc.cycles.max_bounces=4
sc.render.threads_mode='FIXED';sc.render.threads=3
sc.render.resolution_x=1560;sc.render.resolution_y=1080;sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGBA'
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.34
bpy.context.preferences.filepaths.save_version=0
co=bpy.data.collections.new('PIRATE_SHIP');sc.collection.children.link(co)
studio=bpy.data.collections.new('LOOKDEV_only');sc.collection.children.link(studio)
def obj(name,data,parent=None,coll=co):
    o=bpy.data.objects.new(name,data);coll.objects.link(o);o.parent=parent;return o
def empty(name,parent=None,loc=(0,0,0),scale=.18):
    e=obj(name,None,parent);e.location=loc;e.empty_display_type='PLAIN_AXES';e.empty_display_size=scale;return e
root=empty('PIRATE_ROOT',scale=.45)
body=empty('Deck coordinate system',root,(.27,0,-1.72))
def frames(o,prop,seq):
    for i,v in seq:
        setattr(o,prop,v);o.keyframe_insert(data_path=prop,frame=i)
def finish():
    for f in sc.collection.all_objects:
        if f.animation_data and f.animation_data.action and f.name.startswith('Screw'):
            for l in f.animation_data.action.layers:
                for s in l.strips:
                    for channel in s.channelbags:
                        for curve in channel.fcurves:
                            for k in curve.keyframe_points:k.interpolation='LINEAR'
def mul(col,m):return tuple(min(1.,a*m) for a in col)
def mat(name,col,rough=.48,metal=.0,light=None,scale=None,bump=.1,depth=.009):
    m=bpy.data.materials.new('HMS / '+name);m.use_nodes=True
    m.diffuse_color=(*col,1)
    nt=m.node_tree;node=nt.nodes.new;link=nt.links.new;bs=nt.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*col,1)
    bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
    if light:
        bs.inputs['Emission Color'].default_value=(*light[0],1);bs.inputs['Emission Strength'].default_value=light[1]
    if scale:
        tc=node('ShaderNodeTexCoord');tc.location=(-990,130)
        vm=node('ShaderNodeVectorMath');vm.operation='MULTIPLY';vm.inputs[1].default_value=scale;vm.location=(-780,130)
        link(tc.outputs['Object'],vm.inputs[0])
        n=node('ShaderNodeTexNoise');n.inputs['Scale'].default_value=1;n.inputs['Detail'].default_value=4.5;n.inputs['Roughness'].default_value=.58;n.inputs['Distortion'].default_value=.27;n.location=(-560,140)
        link(vm.outputs['Vector'],n.inputs['Vector'])
        ramp=node('ShaderNodeValToRGB');ramp.location=(-305,190)
        rr=ramp.color_ramp;rr.elements[0].color=(*mul(col,.19),1);rr.elements[0].position=.243
        rr.elements[1].color=(*mul(col,1.63),1);rr.elements[1].position=.738
        if metal>.6:
            e=rr.elements.new(.345);e.color=(.023,.086,.074,1)
        link(n.outputs['Fac'],ramp.inputs[0]);link(ramp.outputs[0],bs.inputs['Base Color'])
        bp=node('ShaderNodeBump');bp.inputs['Strength'].default_value=bump;bp.inputs['Distance'].default_value=depth;bp.location=(-240,-130)
        link(n.outputs['Fac'],bp.inputs['Height']);link(bp.outputs['Normal'],bs.inputs['Normal'])
    return m
oak=[mat('Charred teak %d'%i,mul((.174,.061,.019),p),.47,.04,scale=(1.8,22,35),bump=.39,depth=.019) for i,p in enumerate([.5,.66,.77,1.,1.16,1.47])]
deck=mat('Weathered deck',(.215,.119,.051),.63,scale=(1.8,31.,9.),bump=.29)
spar=mat('Oil rubbed spar',(.143,.055,.017),.44,scale=(17,17,1.85),bump=.24)
gold=mat('Polished relief',(.78,.369,.083),.286,.83,((1,.31,.035),.021),scale=(5,5,7),bump=.103)
brass=mat('Verdigris fittings',(.395,.155,.039),.377,.80,scale=(8,7,11),bump=.231)
bronze=mat('Copper sheathing',(.187,.054,.022),.449,.72,scale=(9,9,20),bump=.229)
patina=mat('Patinated copper',(.033,.124,.109),.421,.68,scale=(12,10,14),bump=.235)
steel=mat('Blued steel',(.054,.069,.083),.275,.71,scale=(18,14,15),bump=.123)
dark=mat('Tarred iron',(.009,.013,.015),.438,.53)
shadow=mat('Port interior',(.001,.0015,.002),.78)
rope=mat('Tarred hemp',(.089,.046,.023),.87,scale=(71,71,71),bump=.42)
thread=mat('Hemp highlights',(.254,.131,.048),.77)
red=mat('Lacquered crimson',(.242,.018,.009),.449,.25,scale=(9,8,9))
window=mat('Ambers',(.88,.35,.074),.25,.14,((1,.227,.023),4.6))
flame=mat('Paraffin',(.96,.5,.093),.25,.12,((1,.326,.052),11.4))
glass=mat('Mint glass',(.043,.37,.43),.165,.3,((.057,.84,1.),4.32))
lens=mat('Projector glass',(.25,.84,.91),.155,.27,((.31,.8,1),2.952))
sail=mat('Midnight damask',(.021,.030,.044),.62,scale=(19,17,14),bump=.38,depth=.016)
sail2=mat('Blue sailcloth',(.021,.033,.042),.58,scale=(19,17,14),bump=.35,depth=.015)
for cloth in [sail,sail2]:
    bs=cloth.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Sheen Weight'].default_value=.29;bs.inputs['Sheen Tint'].default_value=(.129,.207,.28,1.)
trim=mat('Tarnished embroidery',(.527,.294,.095),.64,.23,((1,.46,.16),.015))
bone=mat('Old ivory',(.725,.579,.361),.57,.08,((1,.74,.36),.055),scale=(7,7,7))
coat=mat('Indigo greatcoat',(.023,.023,.029),.71)
skin=mat('Copper skin',(.21,.08,.031),.61)
boots=mat('Waxed hide',(.025,.015,.009),.39,.13)
class Batch:
    def __init__(self):
        self.v=[];self.f=[];self.m=[];self.sh=[]
    def add(self,p,f,m,s=True):
        j=len(self.v);self.v.extend(p);self.f.extend(tuple(j+l for l in q) for q in f);self.m.extend([m]*len(f));self.sh.extend([s]*len(f))
    def build(self,name,parent=body,bevel=0,segments=2):
        me=bpy.data.meshes.new(name);me.from_pydata(self.v,[],self.f)
        slots={}
        for m in self.m:
            if m not in slots:slots[m]=len(slots);me.materials.append(m)
        me.polygons.foreach_set('material_index',np.array([slots[m] for m in self.m],dtype=np.int32))
        me.polygons.foreach_set('use_smooth',np.array(self.sh,dtype=bool));me.update()
        o=obj(name,me,parent)
        if bevel:
            b=o.modifiers.new('Edge glints','BEVEL');b.width=bevel;b.segments=segments;b.limit_method='ANGLE';b.angle_limit=.654;b.harden_normals=True
        return o
bones=Batch();fine=Batch();iron=Batch();timber=Batch();lines=Batch();glints=Batch()
A=V((1,0,0));B=V((0,1,0));C=V((0,0,1));O=V((0,0,0))
def frame(n):
    z=V(n).normalized();x=(A if abs(z.x)<.7 else B).cross(z).normalized();return x,z.cross(x),z
def axis_matrix(v):
    a,b,c=frame(v);return M((a,b,c)).transposed()
def block(p,d,m,rot=None,k=iron):
    pos=V(p);x,y,z=[V(t)*v*.5 for t,v in zip((A,B,C),d)]
    if rot is not None:x,y,z=[rot@q for q in (x,y,z)]
    pts=[pos+i*x+j*y+l*z for l in (-1,1) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    k.add(pts,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m,False)
def beam(p,q,wh,m,k=iron):
    p,q=V(p),V(q);v=q-p
    block((p+q)*.5,(*wh,v.length),m,axis_matrix(v),k)
def grid(rows,n,wrap=True):
    return [(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(rows-1) for j in range(n if wrap else n-1)]
def profile(p,axis,levels,m,n=16,k=fine,cap=True):
    p=V(p);x,y,z=frame(axis)
    ray=[x*cos(j*2*pi/n)+y*sin(j*2*pi/n) for j in range(n)]
    verts=[p+z*h+v*r for h,r in levels for v in ray]
    k.add(verts,grid(len(levels),n),m)
    if cap:
        k.add(verts[:n],[tuple(reversed(range(n)))],m,False);k.add(verts[-n:],[tuple(range(n))],m,False)
def rod(p,q,r,m,n=9,k=fine,r2=None):
    p,q=V(p),V(q);v=q-p
    if v.length>.0001:profile(p,v,[(0,r),(v.length,r if r2 is None else r2)],m,n,k)
def tube(path,r,m,n=7,k=lines,closed=False):
    pts=list(map(V,path))
    if closed:pts.append(pts[0])
    vertices=[];x=None
    for j,p in enumerate(pts):
        v=(pts[min(len(pts)-1,j+1)]-pts[max(j-1,0)]).normalized()
        if x is None:x=frame(v)[0]
        y=v.cross(x).normalized();x=y.cross(v).normalized()
        vertices.extend(p+(x*cos(2*pi*q/n)+y*sin(2*pi*q/n))*r for q in range(n))
    k.add(vertices,grid(len(pts),n),m)
def ring(p,ax,r,w,m,n=24,k=fine,sides=6):
    x,y,z=frame(ax);p=V(p);vv=[]
    for j in range(n+1):
        v=x*cos(2*pi*j/n)+y*sin(2*pi*j/n)
        for l in range(sides):
            a=2*pi*l/sides;vv.append(p+v*(r+w*cos(a))+z*(w*sin(a)))
    k.add(vv,grid(n+1,sides),m)
def ball(p,d,m,n=10,l=6,k=fine,rot=None):
    p=V(p);pts=[]
    for i in range(l+1):
        a=pi*(i/l-.5)
        for j in range(n):
            b=2*pi*j/n;v=V((d[0]*cos(a)*cos(b),d[1]*cos(a)*sin(b),d[2]*sin(a)))
            pts.append(p+(rot@v if rot is not None else v))
    k.add(pts,grid(l+1,n),m)
def ropeway(p,q,r=.011,slack=.02,m=rope,k=lines):
    p,q=V(p),V(q)
    tube([p.lerp(q,v)-C*(4*v*(1-v)*slack) for v in (0,.16,.32,.5,.68,.84,1)],r,m,6,k)
def rivet(p,n,r=.023,m=gold,k=glints):
    rod(p,V(p)+V(n)*(.7*r),r,m,6,k,.72*r)
def bulb(p,r=1.,k=glints):
    p=V(p)
    profile(p,C,[(a*r,b*r) for a,b in [(-.132,.044),(-.081,.074),(.063,.089),(.096,.065)]],flame,8,k)
    profile(p,C,[(a*r,b*r) for a,b in [(.062,.104),(.092,.105),(.137,.047),(.163,.024)]],brass,8,k)
    profile(p,C,[(a*r,b*r) for a,b in [(-.158,.026),(-.094,.088),(-.078,.089)]],steel,8,k)
    for f in range(4):
        v=(A*cos(f*pi/2)+B*sin(f*pi/2))*.093*r;rod(p+v-C*.096*r,p+v+C*.066*r,.009*r,dark,5,k)
def include(name):exec(compile((D/name).read_text(encoding='utf-8-sig'),name,'exec'),globals())
for mod in ['hull.py','drive.py','rig.py','crew.py','details.py']:
    if (D/mod).exists():include(mod)
for batch,name,bv in [(timber,'Clinker-built hull | teak & red cedar',.004),(iron,'Deckhouses, armor & railings',.007),(fine,'Brasswork and lathing',0),(lines,'Hawsers, stays & ratlines',0),(glints,'Rivets, filigree and glass',0),(bones,'Whalespine',0)]:
    if batch.v:batch.build(name,body,bv)
finish()
include('studio.py')





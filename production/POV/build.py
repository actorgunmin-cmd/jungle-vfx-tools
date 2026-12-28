"""Liana / emergency harpoon rig. Units are millimeters in design space."""
import sys,os,time,bpy,bmesh,math,random
from pathlib import Path
from mathutils import Vector, Matrix, Quaternion, Euler
from math import sin,cos,pi,sqrt,atan2
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from motion import *
random.seed(99)
rng=random.uniform
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES';sc.cycles.device='CPU'
sc.render.threads_mode='FIXED';sc.render.threads=4
sc.render.resolution_x=1920;sc.render.resolution_y=1080;sc.render.resolution_percentage=100
sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGBA';sc.render.image_settings.color_depth='8';sc.render.image_settings.compression=15
sc.render.film_transparent=True;sc.render.fps=24
sc.cycles.samples=3;sc.cycles.max_bounces=1;sc.cycles.diffuse_bounces=1;sc.cycles.glossy_bounces=1;sc.cycles.transparent_max_bounces=1
sc.cycles.use_denoising=True;sc.cycles.denoiser='OPENIMAGEDENOISE'
sc.cycles.use_adaptive_sampling=False
if hasattr(sc.cycles,'denoising_use_gpu'):sc.cycles.denoising_use_gpu=False
sc.render.use_persistent_data=True
sc.frame_start=73;sc.frame_end=288
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast'
sc.world=bpy.data.worlds.new('Blue hour / diffuse dome');sc.world.use_nodes=True
sc.world.node_tree.nodes.get('Background').inputs[0].default_value=(.095,.18,.29,1)
sc.world.node_tree.nodes.get('Background').inputs[1].default_value=.46
bpy.context.preferences.filepaths.save_version=0
def obj(name,data=None,parent=None):
 o=bpy.data.objects.new(name,data);sc.collection.objects.link(o)
 if parent is not None:o.parent=parent
 return o
cam=bpy.data.cameras.new('28mm / 36mm');camera=obj('First person',cam);sc.camera=camera
cam.lens=28;cam.sensor_fit='HORIZONTAL';cam.sensor_width=36;cam.clip_start=.015
gun=obj('01   /   weapon recoil');hold=obj('02   /   left hand suspension')
gun.scale=hold.scale=(.001,)*3
for root in [gun,hold]:root.rotation_mode='QUATERNION';root.empty_display_size=30
def mat(name,color,rough=.36,metal=.0,bump=0,scale=1,glow=0,wear=False):
 m=bpy.data.materials.new(name);m.use_nodes=True
 n=m.node_tree.nodes;l=m.node_tree.links.new
 bs=n.get('Principled BSDF')
 bs.inputs['Base Color'].default_value=(*color,1)
 bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
 if glow:
  bs.inputs['Emission Color'].default_value=(*color,1);bs.inputs['Emission Strength'].default_value=glow
 if bump or wear:
  coord=n.new('ShaderNodeTexCoord')
  noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;noise.inputs['Detail'].default_value=2.2
  l(coord.outputs['Object'],noise.inputs['Vector'])
  grad=n.new('ShaderNodeValToRGB')
  a,b=grad.color_ramp.elements;a.position=.19;b.position=.8
  a.color=(*[v*.47 for v in color],1);b.color=(*[v*1.55 for v in color],1)
  l(noise.outputs[0],grad.inputs[0]);l(grad.outputs[0],bs.inputs['Base Color'])
  mr=n.new('ShaderNodeMapRange');mr.inputs['To Min'].default_value=max(.085,rough-.17);mr.inputs['To Max'].default_value=min(.97,rough+.20);l(noise.outputs[0],mr.inputs[0]);l(mr.outputs[0],bs.inputs['Roughness'])
  if bump:
   nb=n.new('ShaderNodeBump');nb.inputs['Strength'].default_value=bump;nb.inputs['Distance'].default_value=.0006;l(noise.outputs[0],nb.inputs['Height']);l(nb.outputs[0],bs.inputs['Normal'])
  if wear:
   geo=n.new('ShaderNodeNewGeometry')
   mn=n.new('ShaderNodeMath');mn.operation='MULTIPLY';mn.inputs[1].default_value=.145;l(noise.outputs[0],mn.inputs[0])
   add=n.new('ShaderNodeMath');add.operation='ADD';l(geo.outputs['Pointiness'],add.inputs[0]);l(mn.outputs[0],add.inputs[1])
   wearfac=n.new('ShaderNodeMapRange');wearfac.inputs['From Min'].default_value=.632;wearfac.inputs['From Max'].default_value=.706;l(add.outputs[0],wearfac.inputs[0])
   mix=n.new('ShaderNodeMixRGB');mix.inputs[2].default_value=(.205,.222,.238,1);l(wearfac.outputs[0],mix.inputs[0]);l(grad.outputs[0],mix.inputs[1]);l(mix.outputs[0],bs.inputs['Base Color'])
 return m
dark=mat('Carbon black / dull polymer',(.016,.019,.024),.42,.22,.17,1.6)
rubber=mat('Rubber gasket',(.006,.008,.011),.58,.04,.25,2)
armor=mat('Oxidized graphite / exposed edges',(.036,.047,.053),.32,.68,.16,.82,wear=True)
armor2=mat('Phosphated steel panels',(.068,.082,.091),.31,.78,.18,.92,wear=True)
gunmetal=mat('Machined steel',(.098,.118,.127),.27,.88,.11,1.2,wear=True)
bright=mat('Fresh abrasion / hardened edges',(.25,.266,.27),.27,.83,.18,1)
brass=mat('Tarnished copper',(.25,.112,.044),.35,.8,.1,1)
red=mat('Rescue vermilion',(.30,.023,.012),.33,.36,.14,.78)
cream=mat('Faded enamel',(.49,.44,.30),.39,.15,.1,1)
cyan=mat('Ice / phosphor',(.03,.68,.60),.27,.4,0,1,2)
alarm=mat('Charge / amber',(.98,.046,.009),.31,.2,0,1,3)
leather=mat('Supple weatherproof leather',(.026,.022,.020),.495,.055,.66,.71)
pad=mat('Leather / raised grip suede',(.044,.042,.040),.52,.04,.62,.79)
thread=mat('Waxed topstitch',(.079,.068,.055),.54,.02)
coat=mat('Wet shell / ripstop',(.026,.034,.041),.43,.12,.48,.95)
liner=mat('Canvas / dyed reinforcement',(.048,.057,.059),.5,.11,.4,1.5)
weave=mat('Cable / carbon braid',(.014,.022,.027),.32,.55,.16,1.2)
wet=mat('Dew / cold specular',(.047,.065,.067),.13,.34)
lens=mat('Multicoated ocular',(.003,.009,.013),.1,.46)
ls=lens.node_tree.nodes;l=lens.node_tree.links.new;bs=ls.get('Principled BSDF')
layer=ls.new('ShaderNodeLayerWeight');layer.inputs['Blend'].default_value=.32;ramp=ls.new('ShaderNodeValToRGB')
a,b=ramp.color_ramp.elements;a.position=.004;a.color=(.004,.009,.017,1);b.position=.062;b.color=(.012,.042,.051,1)
for loc,col in [(.022,(.012,.12,.15,1)),(.046,(.035,.022,.105,1)),(.12,(.025,.13,.118,1))]:ramp.color_ramp.elements.new(loc).color=col
l(layer.outputs['Facing'],ramp.inputs[0]);geo=ls.new('ShaderNodeNewGeometry')
noise=ls.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=9.;noise.inputs['Detail'].default_value=4
l(geo.outputs['Normal'],noise.inputs['Vector'])
reflection=ls.new('ShaderNodeValToRGB')
a,b=reflection.color_ramp.elements;a.position=.38;a.color=(.002,.005,.01,1);b.position=.68;b.color=(.048,.24,.34,1)
l(noise.outputs[0],reflection.inputs[0])
mix=ls.new('ShaderNodeMixRGB');mix.blend_type='ADD';mix.inputs[0].default_value=.37
l(ramp.outputs[0],mix.inputs[1]);l(reflection.outputs[0],mix.inputs[2])
l(mix.outputs[0],bs.inputs['Base Color']);l(mix.outputs[0],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=.34
parent=gun
def mesh(name,v,f,m,smooth=True,bvl=0):
 me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.materials.append(m)
 me.update();o=obj(name,me,parent)
 if smooth:
  for p in me.polygons:p.use_smooth=True
 if bvl:
  mod=o.modifiers.new('Chamfer','BEVEL');mod.width=bvl;mod.segments=3;mod.harden_normals=True
  mod=o.modifiers.new('Weighted face normals','WEIGHTED_NORMAL');mod.keep_sharp=True
 return o
def grid(name,cross,m,closed=False,caps=True,smooth=True):
 n=len(cross[0]);L=len(cross)
 faces=[]
 for j in range(L if closed else L-1):
  for k in range(n):
   a=j*n;b=((j+1)%L)*n;kn=(k+1)%n
   faces.append((a+k,a+kn,b+kn,b+k))
 if not closed and caps:faces.extend([tuple(reversed(range(n))),tuple(range((L-1)*n,L*n))])
 return mesh(name,[tuple(v) for row in cross for v in row],faces,m,smooth)
def box(p,d,m,b=.7,rot=(0,0,0),name='Panel'):
 x,y,z=[k/2 for k in d]
 verts=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
 faces=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 o=mesh(name,verts,faces,m,False,min(b,min(d)*.45));o.location=p;o.rotation_euler=[radians(k) for k in rot];return o
def lathe(name,p,profile,m,n=40,axis=(0,0,1),caps=True,closed=False):
 z=Vector(axis).normalized();xx=z.orthogonal().normalized();yy=z.cross(xx)
 x=Vector(p)
 cross=[[x+z*t+(xx*cos(k*2*pi/n)+yy*sin(k*2*pi/n))*rad for k in range(n)] for t,rad in profile]
 return grid(name,cross,m,closed,caps)
def cyl(p,r,l,m,axis=(0,0,1),bev=.3,n=36,name='Turned metal'):
 b=min(l*.3,r*.23,bev)
 return lathe(name,p,[(-l*.5,r-b),(-l*.5+b*.3,r-b*.38),(-l*.5+b,r),(l*.5-b,r),(l*.5-b*.3,r-b*.38),(l*.5,r-b)],m,n,axis)
def ball(p,d,m,rot=(0,0,0),n=20,name='Referent'):
 M=Euler(tuple(map(radians,rot))).to_matrix()
 x,y,z=d
 return grid(name,[[Vector(p)+M@Vector((x*cos(a)*cos(k*2*pi/n),y*cos(a)*sin(k*2*pi/n),z*sin(a))) for k in range(n)] for a in np.linspace(-pi*.497,pi*.497,int(n*.66))],m)
def wire(points,r,m,name='Seam',n=7):
 P=[Vector(p) for p in points];cross=[]
 for j,p in enumerate(P):
  z=(P[min(len(P)-1,j+1)]-P[max(0,j-1)]).normalized()
  if j==0:a=z.orthogonal().normalized()
  b=z.cross(a).normalized();a=b.cross(z).normalized()
  cross.append([p+r*(a*cos(k*2*pi/n)+b*sin(k*2*pi/n)) for k in range(n)])
 return grid(name,cross,m)
def bolt(p,r,ax=(-1,0,0)):
 cyl(p,r*1.15,.82,rubber,ax,.15,22)
 p=Vector(p)+Vector(ax)*.7;cyl(p,r,1.3,gunmetal,ax,.25,20)
 cyl(p+Vector(ax)*.73,r*.53,.3,rubber,ax,.07,6)
def text(txt,p,size,m,side=True):
 font=bpy.data.curves.new(txt,'FONT');font.body=txt;font.size=size;font.align_x='CENTER';font.align_y='CENTER';font.materials.append(m)
 o=obj('Laser mark / '+txt,font,parent);o.location=p
 if side:o.rotation_euler[1]=-pi/2
 return o
# Muzzle aperture, ventilated shroud, gas piston, upper castellated handguard.
lathe('Flash hood',(0,0,0),[(0,14),(0,20.2),(1.2,21),(9,21),(11,19.5),(42,19.5),(45,21),(57,21),(59,18.6),(59,14)],armor2,64,closed=True)
cyl((0,0,25),14,9,rubber)
for j in range(12):
 phi=j*pi/6
 box((19.5*cos(phi),19.5*sin(phi),28),(1.4,6,22),rubber,.6,(0,0,j*30))
for z,rr,l,m in [(12,20.1,2,bright),(45,21.3,3,gunmetal),(53,21.5,2,brass),(102,14,104,gunmetal),(83,16.8,12,armor),(150,18,32,dark)]:
 cyl((0,0,z),rr,l,m)
for j in range(6):cyl((0,0,64+j*4),14.8,1.35,armor2)
box((0,-2,236),(74,82,195),armor,6)
box((0,-6,154),(82,86,29),armor2,5)
box((0,-29,202),(69,45,119),dark,6)
for s in [-1,1]:
 box((38*s,1,238),(7,62,140),dark,3)
 for j in range(8):
  z=182+j*15
  box((s*42,-5,z),(5,41,10),armor2,1.6,(13,0,0))
  box((s*45,3,z),(1,10,5),rubber,.4,(13,0,0))
  box((s*40,24,z),(2,6,11),rubber,.6)
 box((s*38,0,144),(7,43,12),armor,2)
 for z in [156,299,312]:
  for yy in [26,-29]:bolt((41*s,yy,z),3.8,(s,0,0))
 cyl((s*29,-32,263),13.4,156,gunmetal,bev=2)
 for z in range(199,327,18):cyl((s*29,-32,z),14.3,3,armor)
box((0,42,280),(31,8,282),dark,1)
for j in range(28):box((0,48,145+j*10),(39,8,6.5),armor2,.85)
box((0,58,148),(11,20,8),armor,2)
ball((0,69,149),(2.6,2.6,2.6),cyan,n=10)
# Stock, contoured action plates and visible service fasteners
box((0,0,413),(94,86,220),armor,8)
box((0,18,428),(99,47,202),armor2,7)
box((0,-21,376),(96,69,111),armor,7)
box((0,-3,535),(81,72,110),dark,5)
box((0,1,583),(86,74,22),armor,4)
for z in (310,316,495,501,555,562,570):box((0,2,z),(97,84,3.4),gunmetal,.88)
for s in [-1,1]:
 ax=(s,0,0)
 box((50*s,17,398),(5,33,139),armor,2)
 box((53*s,18,386),(2,19,97),rubber,.95)
 cyl((55*s,18,386),5,86,gunmetal,bev=.4)
 box((56*s,17,409),(4,16,29),armor2,1.6)
 box((52*s,-18,379),(7,40,121),armor2,3.4)
 box((56*s,-20,379),(3,24,92),dark,1.1)
 for z in [326,380,432,476,518]:
  bolt((54*s,30,z),3.2,ax)
  bolt((55*s,-6,z),3.7,ax)
 for z in [330,431,477]:
  bolt((55*s,-33,z),3.,ax)
 for z in [449,455,461,467]:box((54*s,18,z),(3,18,3),rubber,.35,(22,0,0))
 for z,m in [(346,cyan),(364,alarm)]:
  cyl((58*s,-18,z),6.7,1.8,gunmetal,ax);cyl((60*s,-18,z),4.9,2,rubber,ax)
  cyl((61*s,-18,z),2.3,1.4,m,ax)
 cyl((52*s,14,492),17,8,armor,ax,1.8);cyl((57*s,14,492),13,5,gunmetal,ax,1)
 cyl((60*s,14,492),9,3,dark,ax)
 box((63*s,15,487),(4,7,22),red,1.4,(-29,0,0))
 text('LX  /  07    02',(-58,-18,399),6.6,cream)
 text('FOREST   DIV.',(-58,-26,397),4.3,cream)
 for z in (498,505):box((51*s,4,z),(2.3,52,3.5),red,.4)
# Optic collared rangefinder offset 9mm starboard
x,y0=9,104
box((x,52,410),(55,10,147),armor,2)
for z in (359,462):
 box((x,65,z),(45,26,27),armor2,3)
 box((x,75,z),(54,12,34),gunmetal,3)
 for j in [-1,1]:bolt((x+j*24,64,z),5,(j,0,0))
cyl((x,y0,403),35,220,armor,bev=3)
for z,r0,l,m in [(283,39,44,armor2),(265,40,9,dark),(303,40,9,gunmetal),(324,36,7,brass),(331,36,5,dark),(357,40,20,armor2),(462,40,21,armor2),(481,37,8,dark),(505,41,22,gunmetal),(525,43,26,armor),(540,45,8,rubber),(544,41,2,armor2),(546,38,2,dark),(547,35,1,brass),(547.9,34,1,rubber)]:
 cyl((x,y0,z),r0,l,m,bev=min(2,l*.2),n=64)
for j in range(40):
 a=j*pi/20
 for z,r0,h in [(504,41,16),(525,43,18),(279,39,14)]:
  box((x+r0*cos(a),y0+r0*sin(a),z),(2.4,3.5,h),armor2,.57,(0,0,j*9))
 box((x+40*cos(a),y0+40*sin(a),544.9),(3 if j%5==0 else 1.8,.72,.28),cream,.0,(0,0,j*9))
ball((x,y0,548),(32,32,4),lens,n=58,name='Polarized ocular glass')
for r0 in [25,27.4,30.4]:
 a=np.linspace(.52,1.93,32)
 wire([(x+r0*cos(k),y0+r0*sin(k),548+4*sqrt(1-(r0/32)**2)) for k in a],.4,gunmetal)
for j in range(4):
 a=j*pi/2
 wire([(x+r*cos(a),y0+r*sin(a),552.15-.0015*r*r)for r in [5,12,18,22]],.23,cyan)
ball((x,y0,552.3),(1.1,1.1,.61),alarm,n=12)
for ax in [(-1,0,0),(0,1,0)]:
 p=Vector((x,y0,414));a=Vector(ax)
 for shift,r0,h,m in [(35,19,14,armor2),(43,16,4,rubber),(49,20,10,gunmetal),(56,17,4,armor),(59,8,2,armor2)]:
  cyl(p+a*shift,r0,h,m,ax,bev=1)
 for j in range(24):
  t=j*pi/12
  v=(Vector((0,1,0)) if ax[0] else Vector((1,0,0)))*cos(t)+Vector((0,0,1))*sin(t)
  cyl(p+a*49+v*20,1.1,7,dark,ax,n=8)
 bolt(p+a*61,4,ax)
for z in [360,462]:
 box((x-39,y0,z),(10,25,23),armor,2)
 for q in [-1,1]:bolt((x-44,y0+q*6,z),3)
# Machining scars and wet beads on silhouette surfaces
for j in range(126):
 z=rng(316,505);v=rng(4,37)
 side=-56 if v<24 else -52.6
 wire([(side,v,z),(side-.12,v+rng(-2,2),z+rng(2,11))],rng(.065,.23),random.choice([bright,gunmetal,dark]),'Nick',4)
for j in range(75):
 z=rng(174,512);q=rng(.22,2.28)
 if z<314:
  p=(rng(-30,30),39,z)
 else:
  rr=35.2
  if min(abs(z-360),abs(z-462))<13:rr=40
  if z>=495:rr=42
  p=(x+rr*cos(q),y0+rr*sin(q),z)
 rr=rng(.4,1.75);ball(p,(rr,rr*.8,rr*1.25),wet,n=8,name='Droplet')
# Stock cheekpiece, field repairs and numbered housings
for side in (-1,1):
 box((side*31,28,564),(17,25,69),armor,4.,(0,0,side*8),'Stock slider')
 for y1 in (27,-26):bolt((side*32,y1,594.0),5,(0,0,1))
 for z in (541,549,557,565,573):box((side*41,23,z),(3.1,14,3.3),rubber,1.2,(23,0,0),'Flute')
 for t in range(3):box((side*31,13-t*5,595.2),(12,2.8,2),gunmetal,.61)
box((0,28,595),(38,12,2.3),rubber,.72)
text('L X    0 7',(0,28,596.4),6.5,cream,False)
for z,r,m in [(594,24,gunmetal),(597,23,armor),(600,21,dark),(602,20,brass),(604,20,armor2)]:
 cyl((0,0,z),r,3.1,m)
for k in range(26):
 a=k*2*pi/26
 cyl((21*cos(a),21*sin(a),601),1.34,7,armor2,n=10)
for j in range(24):
 x1=rng(-36,36);y1=rng(-27,31)
 if abs(y1)<20 and abs(x1)<22:continue
 wire([(x1,y1,594.2),(x1+rng(-4,5),y1+rng(-4,2),594.2)],.15,bright,'Mounting wear',4)
# Stock tubes and grip
for z in [604,634,715]:cyl((0,1,z),19,8,armor)
cyl((0,1,676),13,181,gunmetal)
box((0,-88,483),(41,121,49),dark,9,(-14,0,0))
wire([(0,-35,404),(0,-69,404),(0,-84,417),(0,-85,488)],6,gunmetal,'Guard')
def finger(points,r,m=leather,knuckle=True):
 P=[Vector(p) for p in points]
 P=[P[0]-(P[1]-P[0])*.3]+P+[P[-1]+(P[-1]-P[-2])*.32]
 samples=[];rr=[]
 for j in range(1,len(P)-2):
  a,b,c,d=P[j-1:j+3]
  for s in range(6):
   t=s/6
   samples.append((2*b+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3)*.5)
   radius=r*(1-.19*(j-1+t)/(len(P)-3))*(1-.082*np.exp(-((t-.04)/.15)**2))
   rr.append(float(radius))
 samples.append(P[-2]);rr.append(.69*r)
 z=(samples[-1]-samples[-2]).normalized();tail=samples[-1]
 for a,b in [(.27,.633),(.52,.455),(.68,.25),(.74,.038)]:samples.append(tail+z*a*r);rr.append(b*r)
 cross=[];seam=[]
 for j,p in enumerate(samples):
  z=(samples[min(j+1,len(samples)-1)]-samples[max(j-1,0)]).normalized()
  if j==0:a=Vector((0,1,0))
  b=z.cross(a).normalized();a=b.cross(z).normalized()
  cross.append([p+rr[j]*(a*cos(k*pi/9)*.94+b*sin(k*pi/9)) for k in range(18)])
  seam.append(p+rr[j]*(a*.84+b*.47))
 grid('Flex / stitched glove',cross,m)
 wire(seam,.36,thread,'Thread',5)
 if knuckle:
  for t in [6,12,18]:
   if t+2>=len(samples):continue
   for q in [t-1,t+1]:
    wire(cross[q]+[cross[q][0]],.4,dark,'Pleat',5)
def sleeve(start,end,r1,r2):
 p,q=Vector(start),Vector(end);z=(q-p).normalized()
 x=z.orthogonal().normalized();yy=z.cross(x)
 rows=[]
 for j in range(101):
  t=j/100
  r=r1+(r2-r1)*t
  row=[]
  for k in range(68):
   a=k*2*pi/68
   h=t*58+2.7*sin(a*2+t*5.5)+1.3*cos(a*4-t*13)
   w=1+.039*sin(h)+.028*cos(h*1.7)+.044*cos(a*6+1.7*t)+.03*sin(a*9+1.1*t)+.009*sin(2.4*h)
   row.append(p+(q-p)*t+r*w*(x*cos(a)+yy*sin(a)))
  rows.append(row)
 grid('Crushed shell / sleeve',rows,coat)
 for k in [11,13,43,45]:wire([row[k] for row in rows],.64,liner)
 for u,l,r,m in [(0,10,r1+1.5,dark),(15,23,r1+3,liner),(26,4,r1+5,dark),(4,3,r1+4,pad),(21,1,r1+4,thread)]:
  cyl(p+z*u,r,l,m,z,bev=1.2)
# Right glove, thumb lapped over the receiver edge
ball((16,-92,514),(41,47,54),leather,(12,18,0),32,'Firing palm')
for j in range(3):
 yy=-88-19*j
 finger([(20,yy,500),(9,yy,465),(-6,yy,454),(-22,yy-1,466),(-24,yy,489)],11-j*.63)
finger([(27,-78,498),(23,-66,461),(18,-64,427),(-3,-61,417),(-13,-66,434)],11)
finger([(2,-83,544),(-30,-67,527),(-52,-42,492),(-55,-34,470),(-53,-28,449)],16)
sleeve((35,-113,540),(131,-185,789),47,72)
# Suspension line and glove, hanging at arm's length
parent=hold
cyl((0,0,0),15.3,605,weave,(0,1,0))
for s in [-1,1]:
 for k in range(10):
  profile=[];fiber=[]
  for j in range(426):
   t=-319+1.21*j; a=s*t*.036+k*2*pi/10
   dr=1.17*s*cos(.36*t+pi*k)
   er=Vector((cos(a),0,sin(a)))
   et=Vector((-sin(a),-.60*s,cos(a))).normalized()
   p=Vector((0,t,0))+er*(16+dr)
   profile.append([p+er*1.7*cos(q*pi/5)+et*4.5*sin(q*pi/5) for q in range(10)])
   if s==1 and k%4==0:fiber.append(p+er*1.65)
  grid('Braid / intertwined twill',profile,weave)
  if fiber:wire(fiber,.29,cyan,'Photoluminescent tracer',5)
for v,r,l,m in [(84,21,43,gunmetal),(64,22,4,dark),(104,22,4,dark),(84,21.7,6.6,red),(89,21.3,1,bright),(79,21.3,1,bright)]:
 cyl((0,v,0),r,l,m,(0,1,0))
ball((-30,-6,11),(26,58,34),leather,(0,10,5),36,'Left palm')
ball((-27,-23,23),(23,31,25),pad,(0,10,5),28,'Thumb reinforcement')
for j in range(4):
 high=32-j*21.2
 rr=13.5-j*.67
 finger([(-38,high,9),(-30,high,-17),(-6,high,-29),(18,high,-22),(29,high-1,-1),(22-j*.8,high-3,19),(7+j*1.7,high-5,24)],rr)
 # Topstitched pads along the proximal and distal glove flanges.
 ball((16+j*.65,high-4,29.1-j*.46),(11.7-j,8.4-.46*j,4.6),(pad if j<3 else dark),(-6,15,6),18,'Finger / suede facing')
 for side in [-1,1]:
  v=high-4+side*(6.2-.37*j)
  pts=[(7.,v-1,32-j*.39),(12.,v,32.7-j*.39),(17.,v+.22,32-j*.39),(21.,v+.55,31-j*.39),(25.,v+1,29-j*.39),(27.,v+2,26-j*.39)]
  wire(pts,.58,dark,'Recessed seam')
  for aa,bb in zip(pts[:-1],pts[1:]):
   V=Vector(aa); W=Vector(bb)
   wire([V.lerp(W,.18)+Vector((.33,0,.38)),V.lerp(W,.74)+Vector((.33,0,.38))],.31,thread,'Waxed needlework',5)
 for k in range(3):
  v=26+k*2
  wire([(v-.2,high-9,26-k*1.7),(v+1.8,high-5,25.7-k*1.7),(v+2,high,25-k*1.7),(v,high+3,24-k*1.7)],.55,dark,'Flex channels')

 ball((27,high,-2),(13-j*.56,10.7-j*.51,13.5-j*.6),pad,(0,-14,0),18,'Knuckle guard')
 for t in [-4,0,4]:
  wire([(31,high-8,t+5),(37.6-j*.48,high-4,t+4),(39.1-j*.53,high,t+3),(37.3-j*.5,high+4,t+2),(31,high+8,t+1)],.65,dark,'Knuckle ridge')
finger([(-45,-31,13),(-34,-8,32),(-20,17,37),(-6,33,36),(13,43,27),(24,46,13)],15.7)
for k in range(5):
 p=Vector((-24+k*3.3,10+k*4.05,51.6-.5*abs(k-2)))
 box(p,(16,3.9,2.9),pad,1.4,(0,-17,-39),'Thumb / ballistic rib')
wire([(-45,-21,40),(-32,-4,45),(-26,10,48),(-11,30,48),(7,43,39),(19,49,28)],.69,dark,'Thumb facing')
for k in range(3):
 wire([(-9+3*k,32+3*k,49-1.2*k),(-4+3*k,29+3*k,48-1.2*k),(2+3*k,25+3*k,44-1.4*k)],.51,dark,'Thumb crease')
for k in range(8):
 wire([(-54+3*k,-15+2*k,30+1.1*k),(-49+3*k,-19+2*k,35+k),(-44+3*k,-25+2*k,34+k)],.42,thread,'Cuff welt')

ball((-34,-7,42),(14,26,5),pad,(0,0,-28),24,'Thumb slider')
for j in range(4):box((-29-j*2,5-j*5,47),(17,2.6,1.55),rubber,.52,(0,0,27))
sleeve((-40,-54,16),(-176,-309,134),48,72)
# Camera and environment
def lamp(name,loc,color,power,size,kind='AREA',target=(0,0,-.70),root=None):
 data=bpy.data.lights.new(name,kind);o=obj(name,data,root)
 o.location=loc;data.energy=power;data.color=color
 if kind=='AREA':
  data.shape='DISK';data.size=size;o.rotation_euler=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
 else:data.shadow_soft_size=size
 return o
lamp('Cold rain / upper rim',(.21,.69,-1.39),(.32,.57,1),34,.60)
lamp('Mint canopy / bounce',(-.58,.07,-.84),(.18,1.,.71),10,.47)
lamp('Sky port / glint',(-.48,.42,.015),(.45,.61,.85),12,.7)
lamp('Wet steel rim',(.95,-.15,-.62),(.22,.51,.89),17,.48)
pulse=lamp('Pulse / muzzle',(0,39,-23),(1,.03,.24),0,.064,'POINT',root=gun)
spill=lamp('Pulse / local',(-130,118,208),(1,.026,.245),0,.18,'POINT',root=gun)
for i in indices:
 f=i+1;m,q,g,w=pose(i)
 for root,xyz,Q in [(gun,m,q),(hold,g,w)]:
  root.location=xyz;root.rotation_quaternion=Matrix(Q.tolist()).to_quaternion()
  root.keyframe_insert(data_path='location',frame=f);root.keyframe_insert(data_path='rotation_quaternion',frame=f)
 flash=[1.,.24,.036,0,0][i%5]
 for li,p in ((pulse,5.8),(spill,2.1)):
  li.data.energy=p*flash;li.data.keyframe_insert(data_path='energy',frame=f)
sc.frame_set(86)
sc.render.filepath='//weapon/'
bpy.ops.wm.save_as_mainfile(filepath=str(R/'Liana_POV.blend'))
if '--test' in sys.argv:
 sc.cycles.samples=3;sc.render.resolution_percentage=100
 for i in (85,):
  sc.frame_set(i+1);sc.render.filepath=str(R/f'check{i}.png')
  bpy.ops.render.render(write_still=True)


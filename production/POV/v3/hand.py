"""Replace only the suspended hand in the independently loaded V2 rig. All measurements in mm."""
import bpy,numpy as np,sys,math,os,time
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from anatomy import *
s=bpy.context.scene
player=s.collection.children['POV_PLAYER'];hold=next(o for o in player.objects if 'left hand suspension' in o.name)
for o in list(hold.children):
 if not o.name.startswith(('Turned metal','Braid / ','Photoluminescent tracer')):
  bpy.data.objects.remove(o,do_unlink=True)
s.cycles.device='CPU';s.cycles.denoising_use_gpu=False;s.render.threads_mode='FIXED';s.render.threads=int(os.getenv('NUM',2))
def shape(name,P,faces,material,colors=None):
 me=bpy.data.meshes.new(name);me.vertices.add(len(P));me.loops.add(faces.size);me.polygons.add(len(faces))
 me.vertices.foreach_set('co',np.ascontiguousarray(P,'f').ravel())
 me.loops.foreach_set('vertex_index',np.ascontiguousarray(faces,'i').ravel())
 me.polygons.foreach_set('loop_start',np.arange(0,faces.size,faces.shape[1],dtype='i'))
 me.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
 me.materials.append(material)
 me.update()
 o=bpy.data.objects.new(name,me);player.objects.link(o);o.parent=hold
 if colors is not None:
  col=me.color_attributes.new(name='Dermis',type='FLOAT_COLOR',domain='POINT')
  rgba=np.ones((len(P),4),'f');rgba[:,:3]=colors
  col.data.foreach_set('color',rgba.ravel())
 return o
def surface(name,rough=.538,sub=.14,isnail=False):
 m=bpy.data.materials.new(name);m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links.new;b=N.get('Principled BSDF')
 b.inputs['IOR'].default_value=1.465 if isnail else 1.375
 b.inputs['Specular IOR Level'].default_value=.465 if isnail else .385
 b.inputs['Subsurface Weight'].default_value=sub;b.inputs['Subsurface Scale'].default_value=.00121
 b.inputs['Subsurface Radius'].default_value=(1,.52,.26)
 b.inputs['Coat Weight'].default_value=.122 if isnail else .045
 b.inputs['Coat Roughness'].default_value=.255 if isnail else .326
 col=N.new('ShaderNodeAttribute');col.attribute_name='Dermis'
 uv=N.new('ShaderNodeTexCoord').outputs['Object']
 def noise(scale,detail,distort=0):
  n=N.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Distortion'].default_value=distort
  L(uv,n.inputs[0]);return n.outputs[0]
 def remap(sock,lo,hi,a,z):
  node=N.new('ShaderNodeMapRange')
  for i,x in enumerate([lo,hi,a,z]):node.inputs[i+1].default_value=x
  L(sock,node.inputs[0]);return node.outputs[0]
 def mul(a,d):
  mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1;L(a,mix.inputs[1]);L(d,mix.inputs[2]);return mix.outputs[0]
 large=noise(.08,5.15,.17);wrinkle=noise(.53,3.31,.28);cells=noise(3.16,3.4,.18)
 C=mul(col.outputs['Color'],remap(large,.27,.74,.954 if isnail else .824,1.076 if isnail else 1.177))
 C=mul(C,remap(wrinkle,.29,.66,.97 if isnail else .86,1.02 if isnail else 1.11));L(C,b.inputs['Base Color'])
 L(remap(wrinkle,.33,.68,rough-.083,rough+.10),b.inputs['Roughness'])
 if not isnail:
  L(remap(noise(.148,3.5),.34,.70,.002,.087),b.inputs['Coat Weight'])
  L(remap(noise(.449,4.2),.34,.68,.23,.48),b.inputs['Coat Roughness'])
  pores=N.new('ShaderNodeTexVoronoi');pores.feature='DISTANCE_TO_EDGE'
  pores.inputs['Scale'].default_value=1.14;L(uv,pores.inputs[0]);groove=remap(pores.outputs[0],0,.136,0,.954)
 normal=None
 for img,d,r in [(wrinkle,.00044,.29),(cells,.00023,.314)]+([] if isnail else [(groove,.000086,.199)]):
  bump=N.new('ShaderNodeBump');bump.inputs['Distance'].default_value=d;bump.inputs['Strength'].default_value=r*(.27 if isnail else 1)
  L(img,bump.inputs['Height'])
  if normal:L(normal,bump.inputs['Normal'])
  normal=bump.outputs[0]
 L(normal,b.inputs['Normal']);L(normal,b.inputs['Coat Normal'])
 return m
skin=surface('Umber / layered tissue',.527,.159)
keratin=surface('Translucent keratin',.389,.193,True)
data=np.load(R/'scratch/tissue.npz')
V=data['V'];F0=data['F'];skin_colors=data['color']
body=shape('04 / Cable hand V3',V,F0,skin,skin_colors)
def nail(j):
 G=nails[j];r,w,L,h=digits[j][-4:]
 # Rounded asymmetric nail plate with a clipped free edge, root crescent and a recessed rim.
 a,b=99,39
 x,y=np.meshgrid(np.linspace(-1,1,b),np.linspace(-1,1,a))
 theta=np.arctan2(y,x)
 # Radial map from square grid to the worn curved perimeter.
 U=w*np.cos(theta);T=L*.5*np.sin(theta);lo=np.zeros_like(U);hi=lo+1.7
 for k in range(14):
  q=(hi+lo)*.5
  side=plate_edge(j,U*q,T*q)
  hi=np.where(side>0,q,hi);lo=np.where(side<=0,q,lo)
 f=np.maximum(np.abs(x),np.abs(y))*q
 u=U*f;t=T*f
 d=plate_edge(j,u,t)
 z=nail_height(j,u,t)+.058-.124*smooth((d+.41)/.459)+.0047*np.cos(4.9*u+.13*t)+.071*(1-(u/w)**2)*gauss(t,L*.33)
 fk=[]
 for i in range(a-1):
  for k in range(b-1):
   v=i*b+k;fk.append((v,v+1,v+b+1,v+b))
 c=np.ones((*u.shape,3))*np.array([.219,.101,.07])
 def blend(t,rgb):c[:]+=sat(t)[:,:,None]*(np.asarray(rgb)-c)
 blend(gauss(t+L*.41,1.00),(.188,.076,.058))
 blend(.34*smooth((-L*.251-t-.079*u*u+.157*np.sin(.943*u+j))/.896),(.332,.224,.172))
 blend(.13*gauss(u+.028*t*t,1.9),(.393,.198,.17))
 blend(.23*gauss(t-2.8,.66),(.263,.107,.066))
 blend(.285*gauss(t-L*.16,1.27),(.306,.139,.106))
 blend(.27*smooth((d+.374)/.538)*smooth((.39*L-t)/(.37*L)),(.123,.054,.032))
 blend(.848*smooth((t+.031*u*u-L*(.385+.023*sin(j*1.82))-.139*np.sin(1.29*u+j)-.086*u*sin(j)-.063*np.cos(3.1*u))/.485),(.446,.293,.221))
 # Directional nail growth, a little compressed tissue at the nail root,
 # and a thin irregular translucent strip over the proximal fold.
 proximal=smooth((-t-L*.108)/(L*.284))
 cuticle=smooth((d+.586+.122*np.sin(1.36*u+j*.71)+.068*np.cos(3.34*u+j))/.371)*proximal
 blend(cuticle*.707,(.214,.099,.056))
 side=smooth((np.abs(u)-w*.63)/(w*.25))
 blend(.179*side*smooth((d+1.1)/.73),(.157,.065,.044))
 blend(.084*gauss(u-.36*t+1.04*sin(2.3*j),.735),(.44,.249,.172))
 ridge=.015*np.cos(4.811*u+.312*t)+.023*np.cos(1.74*u-.07*t+j)+.013*np.cos(9.31*u+.162*t+.161*np.cos(.72*t+j))
 c*=1.+ridge[:,:,None]
 z+=.046*cuticle+.119*ridge
 P=point(G,u,t,z)
 return shape('Nail / '+['index','middle','ring','little','thumb'][j],P.reshape(-1,3),np.array(fk,'i'),keratin,c.reshape(-1,3))
nailplates=[nail(j)for j in range(5)]
import cloth,flex
outer,stitched=cloth.sleeve(shape)
for o in [body,*nailplates]:flex.deform(o)
for o in hold.children:
 if o.name.startswith('Photoluminescent tracer'):
  if o.type=='MESH':
   o.data=o.data.copy()
   xyz=np.empty((len(o.data.vertices),3),'f');o.data.vertices.foreach_get('co',xyz.ravel())
   print('cyan bounds',xyz.min(0),xyz.max(0),o.location)
   k=1.-.247*smooth((55.-np.abs(xyz[:,1]))/14.)
   xyz[:,0]*=k;xyz[:,2]*=k
   o.data.vertices.foreach_set('co',xyz.ravel());o.data.update()
  else:print('CYAN TYPE',o.name,o.type)
 if o.name.startswith(('Turned metal','Braid / ','Photoluminescent tracer')):continue
 flex.tilt(o)
s.frame_set(86)
bpy.context.preferences.filepaths.save_version=0
if '--save' in sys.argv:
 bpy.ops.wm.save_as_mainfile(filepath=str(R/('Player_final.blend' if '--final' in sys.argv else os.getenv('BLEND','Player_test.blend'))),compress=True)
if '--test' in sys.argv:
 sys.path.insert(0,str(R.parent.parent/'AE'));import viewmatch;viewmatch.apply_rig(s,player);s.frame_set(86)
 s.cycles.samples=int(os.getenv('SPP',18));s.render.resolution_percentage=100
 s.render.use_border=True;s.render.use_crop_to_border=True
 s.render.border_min_x=0;s.render.border_max_x=.275;s.render.border_min_y=.39;s.render.border_max_y=1
 s.render.filepath=str(R/'qa/refined85.png');bpy.ops.render.render(write_still=True)



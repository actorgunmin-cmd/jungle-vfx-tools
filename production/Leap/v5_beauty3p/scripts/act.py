"""Animated face for the existing canopy creature. Source indices are zero-based.
After body baking, before saving or rendering:
    sys.path.insert(0,'E:/GreenScreen_3D/Expression')
    import act
    act.apply()            # auto-detect Leap, Royal crown, or the rope actor
    # act.apply('royal')   # regular Flight rig on return
    # act.apply('grip')    # regular grip rig
The module never saves or opens files. Only reads the scene's existing character.
"""
import bpy,math,numpy as np
from mathutils import Matrix,Vector,Quaternion
from math import sin,cos,pi,radians
VERSION='A6'
def unit(q):return np.asarray(q,dtype=float)/max(1e-9,np.linalg.norm(q))
def rot(axis,a):return np.asarray(Matrix.Rotation(radians(a),3,axis),float)
def sat(x):return np.clip(x,0.,1.)
def sm(x):x=sat(x);return x*x*(3.-2.*x)
def bell(x,w):return np.exp(-.5*(x/w)**2)
def interp(table,t):
 # Shape-preserving Hermite including explicit rests and asymmetric anticipation.
 a=np.asarray(table,'d');x=a[:,0];Y=a[:,1:]
 d=np.diff(Y,axis=0)/np.diff(x)[:,None];m=np.zeros_like(Y);good=d[1:]*d[:-1]>0
 m[1:-1]=2*d[1:]*d[:-1]/np.where(good,d[1:]+d[:-1],1)*good
 j=np.clip(np.searchsorted(x,t,side='right')-1,0,len(x)-2)
 h=x[j+1]-x[j];u=sat((t-x[j])/h)
 return (1-sm(u))*Y[j]+sm(u)*Y[j+1]+h*u*(1-u)*(m[j]*(1-u)-m[j+1]*u)
H=np.array([.835,-.10,.50])
HB=rot('Y',21)@rot('Z',8)@rot('X',3)@np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
EYES={s:(np.array([k*.29523282,.10071916,.39901763]),np.array([k*.36205158,.30552287,.88066704]))for k,s in [(-1,'L'),(1,'R')]}
def head(P):return (P-H)@HB
def local(P):return P@HB.T+H
def coords(obj):
 v=np.empty((len(obj.data.vertices),3),'f')
 k=obj.data.shape_keys.key_blocks[0].data if obj.data.shape_keys else obj.data.vertices
 k.foreach_get('co',v.ravel())
 return v
def shape(obj,name,V):
 if not obj.data.shape_keys:obj.shape_key_add(name='Basis',from_mix=False)
 name='Act / '+name
 key=obj.data.shape_keys.key_blocks.get(name) or obj.shape_key_add(name=name,from_mix=False)
 key.data.foreach_set('co',np.asarray(V,dtype='f',order='C').ravel())
 key.slider_min=-1.;key.slider_max=1.5
 return key
def muscle(skin,tongue):
 # Work in the sculptor's immutable head frame. No inverse-camera deformations:
 # an occluded cheek stays on its own side as the animal rolls through a backflip.
 V=coords(skin);P=head(V)
 g={skin.vertex_groups[n].index for n in ['head','jaw']}
 # Geometric tests alone are insufficient because a foot can cross below the snout in rest pose.
 active=np.array([sum(a.weight for a in v.groups if a.group in g)for v in skin.data.vertices],'f')
 sel=(active>.026)&(P[:,2]>.02)&(P[:,2]<.65)&(np.abs(P[:,0])<.60)&(P[:,1]>-.55)&(P[:,1]<.46)
 x,y,z=P[sel].T
 valid=sm((active[sel]-.032)/.242)*sm((z-.043)/.144)
 # Restrict relaxation to the connected skin of the snout, never to crossed limbs.
 E=np.empty((len(skin.data.edges),2),'i');skin.data.edges.foreach_get('vertices',E.ravel())
 remap=np.full(len(P),-1,'i');remap[sel]=np.arange(sel.sum())
 edge=remap[E];edge=edge[np.all(edge>=0,axis=1)]
 v0,v1=np.vstack([edge,edge[:,::-1]]).T
 mass=np.maximum(1,np.bincount(v0,minlength=len(x)))[:,None]
 def relax(D,repeats):
  for _ in range(repeats):
   M=np.stack([np.bincount(v0,D[:,j][v1],minlength=len(x)) for j in range(3)],axis=1)/mass
   D=.36*D+.64*M
  return D
 # Loose binding on the old lower lip pulled down the central chin during the nod.
 # Allocate only the anterior part of the throat to the skull, retaining the original jaw action.
 if 'chest' in skin.vertex_groups:
  neck=skin.vertex_groups['chest'];skull=skin.vertex_groups['head']
  carry=sm((z-.064)/.253)*sm((y+.491)/.145)*sm((.49-np.abs(x))/.10)*sm(active[sel]/.09)
  for a,i in enumerate(np.where(sel)[0]):
   if carry[a]<.001:continue
   v=skin.data.vertices[int(i)]
   for wg in v.groups:
    if wg.group==neck.index and wg.weight>.001:
     take=float(wg.weight*carry[a]*.946)
     wg.weight=max(0.,wg.weight-take)
     skull.add([int(i)],take,'ADD')
     break
 keys={}
 def key(tag,dx=0,dy=0,dz=0):
  q=V.copy()
  delta=np.stack(np.broadcast_arrays(dx,dy,dz),axis=-1)*valid[:,None]
  if tag=='Purse':delta=relax(delta,28)
  if tag=='Seal':delta=relax(delta,12)
  if tag in ('Laugh','Puff','Smirk'):delta=relax(delta,6)
  q[sel]+=delta@HB.T
  keys[tag]=shape(skin,tag,q)
 # Material index, wet lip roll and concave oral cavity all travel with these vertices.
 # Interpolate from the two anatomical parabolae to the target upper/lower vermilion.
 px=np.abs(x);s=px/.335;u=np.minimum(1.,s);sg=np.sign(x)
 mid=-.220+.157*u*u
 half=.095*(1.-u*u)
 t=np.clip((y-mid)/np.maximum(.014,half),-1.,1.)
 tilt=sm((.046-y)/.122)*sm((y+.51)/.151)
 mask=tilt*sm((.56-px)/.219)
 centre=-.199+.004*u*u
 radius=.135*np.sqrt(np.maximum(.001,1.-u*u)+.047)-.021
 round_dy=(centre-mid)+t*(radius-half)
 # Tuck both corners inward. Project the ring toward camera in head space,
 # otherwise the two corners would disappear into the rounded muzzle.
 newx=x*(.387+.036*u*u)
  # Preserve the silhouette of the chin. Shape tension falls off away from the lip corners.
 pm=mask*sm((y+.46-.135*u*u)/.184)*sm((.065-y)/.070)
 ry=pm*(1.025-.085*u*u)*sm((y+.419-.155*u*u)/.127)
 key('Purse',(newx-x)*pm,round_dy*ry,(.016+.039*u*u-.016*t)*pm)
 key('Seal',-.064*x*mask,(-.19+.107*u*u-mid+t*(.019*(1.-u*u)-half))*mask,(.011-.014*t)*mask)
 # Deep lower smile, a rolling upper lip and small asymmetric dimples.
 chin=bell(y+.315,.136)*bell(x,.23)
 cheek=bell(px-.357,.117)*bell(y+.123,.109)
 low=sm((.022-y)/.105)
 key('Laugh',(.013*sg*cheek-.011*x*chin)*low,(-.007*chin+.023*cheek+.027*bell(y+.119,.053)*bell(x,.168))*low,(.046*cheek+.008*chin)*low)
 key('Smirk',.017*mask,.064*mask*np.tanh(x/.165)*bell(y+.097,.133),.012*mask*sg*cheek)
 key('Puff',.054*sg*cheek*low,.006*cheek*low,.058*cheek*low)
 key('Cheek',.025*sg*cheek,.033*cheek*low,.029*cheek*low)
 # Socket dilation and raised supraorbital flesh around the eye tool.
 Δ=np.zeros((len(x),3),'d')
 for side in 'LR':
  c,l=EYES[side]
  q=P[sel]-c
  r=np.linalg.norm(q,axis=1)
  Δ+=q*.174*sm((.233-r)/.101)[:,None]
  Δ[:,1]+=.024*bell(q[:,0],.113)*bell(q[:,1]-.15,.075)*bell(q[:,2]+.052,.133)
  lidcheek=bell(q[:,0],.109)*bell(q[:,1]+.152,.068)*bell(q[:,2]-.019,.095)
  key('Crinkle '+side,.011*lidcheek*np.sign(c[0]),.031*lidcheek,.034*lidcheek)
 key('Eyes open',*Δ.T)
 # A forward tongue curl with a real centre groove, and two separate retraction poses.
 # Retraction moves its body clear of the teeth-free lower lip during closed shapes.
 T=head(coords(tongue));x,y,z=T.T
 a=sm((z-.163)/.283);b=sm((z-.183)/.34)
 Q=T.copy()
 h=sat((z-.11)/.35)
 Q[:,0]=x*.712-.061*h*h
 Q[:,1]=-.286+(y+.284)*1.095+.049*np.sin(np.pi*h)+.021*h+.024*bell(x,.027)*sm((y+.303)/.058)*sm((.495-z)/.099)-.012*(x/.206)**2
 Q[:,2]=.11+.628*h
 keys['Tongue curl']=shape(tongue,'Tongue curl',local(Q))
 Q=T.copy();Q[:,0]*=.57;Q[:,1]-=.022*a;Q[:,2]-=.109*a
 keys['Tongue purse']=shape(tongue,'Tongue purse',local(Q))
 Q=T.copy();Q[:,0]*=.87;Q[:,1]+=.036+.015*a;Q[:,2]-=.107*a
 keys['Tongue seal']=shape(tongue,'Tongue seal',local(Q))
 Q=(T-np.array([0.,-.284,.285]))*np.array([.57,.43,.59])+np.array([0.,-.178,.256])
 keys['Tongue tuck']=shape(tongue,'Tongue tuck',local(Q))
 return keys
def socket(node,n):return next(a for a in node.inputs if a.name==n and a.enabled)
def set_col(node,n,x):socket(node,n).default_value=(*x,1.)
def eye_surface(eye):
 # Keep the wet corneal reflection. A denser limbal ring makes the rotation of the pupil readable.
 m=eye.data.materials[0]
 if m.get('ActWet'):return
 m=m.copy();m.name='Act / lagoon iris';m['ActWet']=True;eye.data.materials[0]=m
 n=m.node_tree.nodes;L=m.node_tree.links.new
 a=n.get('Map Range');b=n.get('Map Range.001');mix=n.get('Mix');p=n.get('Principled BSDF')
 if not all((a,b,mix,p)):return
 a.inputs[1].default_value=.160;a.inputs[2].default_value=.209
 b.inputs[1].default_value=.275;b.inputs[2].default_value=.361
 set_col(mix,'A',(.0018,.0034,.0054));set_col(mix,'B',(.013,.134,.117))
 p.inputs['Coat Roughness'].default_value=.061
 p.inputs['Specular IOR Level'].default_value=.435
 p.inputs['Emission Strength'].default_value=.115
 L(p.inputs['Base Color'].links[0].from_socket,p.inputs['Emission Color'])
def lid_surface(lid,side):
 # An actual crease on the rotating lid with diminishing ends and a closed-lid shadow.
 # Its coordinates are assigned to the original skinned vertices; nothing is screen-locked.
 c,l=EYES[side];right=unit(np.cross([0,1,0],l));up=np.cross(l,right)
 q=head(coords(lid))-c
 R=rot(Vector(right),148.0)
 u,v,w=(q@R.T@np.stack([right,up,l],1)/.0946).T
 attr=lid.data.attributes.get('Act_crease') or lid.data.attributes.new('Act_crease','FLOAT_VECTOR','POINT')
 attr.data.foreach_set('vector',np.asarray(np.stack([u,v,w],1),'f').ravel())
 m=lid.data.materials[0].copy();m.name='Act / smile fold '+side;lid.data.materials[0]=m
 N=m.node_tree.nodes;link=m.node_tree.links.new
 at=N.new('ShaderNodeAttribute');at.attribute_name='Act_crease'
 xy=N.new('ShaderNodeSeparateXYZ');link(at.outputs['Vector'],xy.inputs[0]);x,y,z=xy.outputs
 def feed(dst,a):
  if isinstance(a,(int,float)):dst.default_value=a
  else:link(a,dst)
 def mathop(op,*args):
  n=N.new('ShaderNodeMath');n.operation=op
  for k,a in enumerate(args):feed(n.inputs[k],a)
  return n.outputs[0]
 def r(a,b,c):
  n=N.new('ShaderNodeMapRange');feed(n.inputs[0],a);n.inputs[1].default_value=b;n.inputs[2].default_value=c
  return n.outputs[0]
 def mul(a,b):return mathop('MULTIPLY',a,b)
 def add(a,b):return mathop('ADD',a,b)
 def ab(a):return mathop('ABSOLUTE',a)
 width=add(.175,mul(-.085,mul(x,x)))
 centre=add(add(.119,mul(-.666,mul(x,x))),mul(.061 if side=='L'else -.061,x))
 d=ab(add(y,mul(centre,-1.)))
 arc=mul(mul(r(mathop('DIVIDE',d,width),1.18,.37),r(ab(x),.842,.524)),r(z,.15,.58))
 node=N.new('ShaderNodeValue');node.name='Act / crease depth';depth=node.outputs[0];depth.default_value=0.
 arc=mul(arc,depth)
 bs=N.get('Principled BSDF')
 for channel in ('Base Color','Emission Color'):
  inp=bs.inputs[channel]
  if not inp.is_linked:continue
  mix=N.new('ShaderNodeMixRGB');link(inp.links[0].from_socket,mix.inputs[1]);link(arc,mix.inputs[0]);mix.inputs[2].default_value=(.001,.017,.021,1)
  link(mix.outputs[0],inp)
 return depth

# Shape rows: frame, purse, seal, smile, jaw degrees, laugh, puff, lid L/R,
# eye expansion, tongue extension, unilateral smile. The eye leads each nod.
JUMP=[
(207,0,0,.20,-3,0,0,.15,.15,0,0,0),
(208,0,.62,.36,-1,0,.32,.06,.08,.1,0,-.1),
(210,.04,.03,1.05,8,.48,.0,0,0,.53,0,-.41),
(211,.11,.0,1.,9,.66,.0,0,0,.69,0,-.41),
# concentrate, lips pressed
(212.7,.05,.92,.10,-.4,0,.18,0,0,.60,0,0),(214.2,.08,.90,.10,-.5,0,.25,.10,.05,.35,0,.12),(216,0,1.,.12,-.6,0,.42,.16,.24,.12,0,.22),
# airborne: eyes grow, mouth slips open
(217,.25,.25,.10,1.5,0,.10,0,0,.80,0,0),(218.2,.42,0,.15,3.2,.05,0,0,0,1.05,0,-.1),(219.3,.25,.05,.30,3.4,.10,.12,0,.05,.95,0,-.1),
# cheeks pushed, one eye scrunched
(220.4,0,.50,.35,.8,.10,.75,.15,.85,.20,0,.45),(221.8,0,.60,.42,.5,.12,.95,.22,1.,.10,0,.55),(223,.10,.35,.30,1.2,.10,.60,.05,.70,.40,0,.35),
# landing: squeeze shut, open one side first
(224,0,.80,.20,0,0,.60,.92,1.,0,0,0),(225.2,0,1.,.30,-.3,0,.82,1.,1.,0,0,-.2),(226,0,.55,.50,.4,.10,.40,.12,.98,.25,0,-.4),
# hearts! gasp
(226.9,.35,.10,.25,2.4,.03,.10,0,.12,.80,0,-.1),(228,.70,0,.05,5.5,0,0,0,0,1.10,0,0),(229.7,.74,0,.02,5.9,0,.03,0,.04,1.05,0,.05),
# relief, lopsided wink with the tongue
(230.7,.30,.10,.45,3.6,.12,.15,.20,.10,.55,0,.1),(231.7,0,.08,1.02,6.2,.50,.10,.36,.44,.18,0,-.18),(232.8,0,0,1.18,8.3,.70,.05,.30,.18,.30,.12,.08),
(233.7,0,0,1.12,6.,.56,.10,.92,.08,.36,.62,.45),(234.6,0,0,1.13,5.4,.50,.13,1.,.03,.42,1.,.62),(235.3,0,0,1.08,6.5,.50,.16,.98,.10,.34,.90,.48),
# notices the lens, cheek and lips squashed, mischief
(236.1,0,.18,.90,3.4,.24,.36,.30,.14,.70,.34,.35),(236.9,.12,.42,.76,1.3,.10,.76,.05,.26,.84,0,.62),(238.6,.10,.58,.82,1.,.15,1.,.18,.52,.50,0,.74),
(239.8,.26,.50,.55,1.5,.10,.95,.46,.72,.30,0,.5),(242,0,.41,.59,1.1,.18,.40,.5,.61,.27,0,.2)]
LOOK=[
(207,.05,-.10,0,0,0),(208,-.22,.10,-2,-1,1),(210,-.48,-.11,-3,-6,2),
(212,-.31,-.48,1.2,-2.6,-1.7),
(213,-.34,-.42,3,-4,-5),(215.0,-.45,.10,5,-20,-6),(216.4,-.20,.25,9,-36,0),(217.8,-.05,.20,9,-43,4),(220,.05,-.10,5,-46,-8),(222.2,.0,-.40,3,-37,-4),(224.8,-.05,-.28,2,-18,7),(227,-.30,-.10,-4,-3,3),(229.4,-.40,-.25,2,20,-8),(231.8,.05,.10,-10,33,6),(233.2,.0,.0,-12,24,-7),(234.8,.0,.0,-12,10,-11),(236.4,.10,.10,-9,-4,0),(237.8,.15,.10,2,6,8),(239,.30,.0,4,13,13),(241,.30,-.20,-7,6,4),(243,0,0,0,0,0)]
# seconds of the face do not land together: frames of delay per channel (o sh smile jaw laugh puff lidL lidR wide tongue smirk)
LATE=(.45,.35,.75,.30,.85,1.35,.0,.75,-.45,.55,1.15)
def headrot_leap(t):
 p,y,c=interp(LOOK,min(max(t-.35,207.),243.))[2:]
 return rot('Y',y)@rot('Z',c)@rot('X',p)
def quat(p):
 return p.rotation_quaternion.copy() if p.rotation_mode=='QUATERNION' else p.rotation_euler.to_quaternion()
def rotate(p,q,f):
 if p.rotation_mode=='QUATERNION':
  p.rotation_quaternion=q;p.keyframe_insert('rotation_quaternion',frame=f)
 else:
  p.rotation_euler=q.to_euler(p.rotation_mode,p.rotation_euler);p.keyframe_insert('rotation_euler',frame=f)
def rigkeys(s,rig,skin,prefix,T,looks,kind):
 B=rig.pose.bones
 h=B['head'];j=B['jaw']
 smile=skin.data.shape_keys.key_blocks['Smile']
 i0=int(T[0][0]);i1=int(T[-1][0])
 # Snapshot immutable bone rotations before touching any animation curves.
 rows={}
 for i in range(i0-1,i1+2):
  s.frame_set(i+1)
  headpose=np.array(rig.matrix_world@h.matrix@h.bone.matrix_local.inverted())
  cam=np.array(s.camera.matrix_world.translation)
  eye_to_cam=unit((np.linalg.inv(headpose)@np.r_[cam,1])[:3]-H)@HB
  rows[i]=(quat(h),quat(j),smile.value,eye_to_cam,[quat(B['eye_'+k])for k in 'LR'],[B['lid_'+k].rotation_euler.y for k in 'LR'])
 keys=muscle(skin,s.objects[prefix+'Tongue'])
 folds={}
 for k in 'LR':
  eye=s.objects[prefix+'Eye_'+k];lid=s.objects[prefix+'Eyelid_'+k]
  eye_surface(eye);folds[k]=lid_surface(lid,k)
  bone=B['lid_'+k]
  if rig.animation_data:
   for d in rig.animation_data.drivers:
    if d.data_path==bone.path_from_id('rotation_euler') and d.array_index==1:
     rig.animation_data.drivers.remove(d)
 # Bone rotation multiplication in the local coordinate system, preserving the parent motion.
 local_rot=np.array(h.bone.matrix_local.to_3x3()).T@HB
 prevq={}
 def anim(p,q,f):
  ref=prevq.get(p.name)
  if ref is not None and q.dot(ref)<0:q=-q
  prevq[p.name]=q.copy();rotate(p,q,f)
 for i in range(i0-1,i1+2):
  f=i+1
  hq,jq,sm0,gaze,eyes0,lids0=rows[i]
  if kind=='leap':o,sh,smi,jaw,laugh,puff,left,right,wide,tong,smirk=[interp(T,min(max(i-d,i0),i1))[c] for c,d in enumerate(LATE)]
  else:o,sh,smi,jaw,laugh,puff,left,right,wide,tong,smirk=interp(T,i)
  o*=.914;sh*=.868
  gx,gy,pitch,yaw,cant=interp(looks,min(i+.8,looks[-1][0])) if kind=='leap' else interp(looks,i)   # pupils lead, skull follows
  if kind=='leap':pitch=yaw=cant=0.                      # head turn already lives in the body pass, so the gills trail it
  keep=i<i0 or i>i1
  if keep:
   o=sh=wide=puff=tong=smirk=laugh=0.
   gx=gy=pitch=yaw=cant=0.
   left,right=[v/2.583087 for v in lids0]
   smi=sm0
  headrot=rot('Y',yaw)@rot('Z',cant)@rot('X',pitch)
  if kind=='leap':
   q=hq@Matrix((local_rot@headrot@local_rot.T).tolist()).to_quaternion()
   anim(h,q,f)
  else:headrot=np.eye(3)
  anim(j,jq if keep else Quaternion((1,0,0),radians(-float(jaw))),f)
  smile.value=float(smi);smile.keyframe_insert('value',frame=f)
  g=unit(headrot.T@gaze);front=float(sm((g[2]-.185)/.52))
  for a,k in enumerate('LR'):
   blink=float(sat([left,right][a]))
   eye=B['eye_'+k];lid=B['lid_'+k]
   # A soft converging gaze. Never counter-rotate against the body on the blind side of the flip.
   c,l=EYES[k]
   toward=unit(g*front+(1.-front)*np.array([0.,0.,1.]))
   target=unit(toward*.71+l*.29+np.array([gx-.048*np.sign(c[0]),gy,0.]))
   if target@l<.52:target=unit(l*.44+.67*target)
   v=Vector(np.array(eye.bone.matrix_local.to_3x3()).T@HB@target)
   q=eyes0[a] if keep else Vector((0,1,0)).rotation_difference(v)
   anim(eye,q,f)
   r=1.+.174*wide
   for ob in (eye,lid):
    ob.scale=(r,r,r);ob.keyframe_insert('scale',frame=f)
   lid.rotation_euler.y=blink*2.5830872;lid.keyframe_insert('rotation_euler',index=1,frame=f)
   depth=folds[k];depth.default_value=0. if keep else float(sm((blink-.62)/.31));depth.keyframe_insert('default_value',frame=f)
  tuck=float(sm((i-215.45)/1.6)*sm((222.69-i)/1.9)) if kind=='leap' else 0.
  values={'Purse':o,'Seal':sh,'Laugh':laugh,'Puff':puff,'Cheek':.312*laugh+.075*sh,'Smirk':smirk,
          'Crinkle L':(left**1.65 if not keep else 0.),'Crinkle R':(right**1.65 if not keep else 0.),'Eyes open':wide,
          'Tongue curl':tong*(1-tuck),'Tongue purse':o*(1-tuck),'Tongue seal':sh*(1-tuck),'Tongue tuck':tuck}
  for k,b in keys.items():
   b.value=float(values[k]);b.keyframe_insert('value',frame=f)
 print('ACT',VERSION,kind,i0,i1,list(keys),flush=True)
def apply(kind=None):
 s=bpy.context.scene;frame=s.frame_current;sub=s.frame_subframe
 if kind is None:kind='grip' if 'Flight_Rig' not in s.objects else ('royal' if 'CROWN_ROOT' in s.objects or s.frame_start>=285 else 'leap')
 if kind not in ('leap','royal','grip'):raise ValueError(kind)
 grip=kind=='grip';prefix='' if grip else 'F_'
 rig=s.objects['Axolotl_Rig' if grip else 'Flight_Rig'];skin=s.objects['Axolotl_Skin' if grip else 'Flight_Skin']
 if rig.get('Act_'+kind):return False
 if kind=='leap':T,G=JUMP,LOOK
 elif kind=='royal':T,G=RETURN,RETURN_LOOK
 else:T,G=GRIP,GRIP_LOOK
 try:
  rigkeys(s,rig,skin,prefix,T,G,kind)
  rig['Act_'+kind]=VERSION
 finally:s.frame_set(frame,subframe=sub)
 return True
# Rope entry, spot the spinning crown, catch, put it on, pose and look after it as it flies.
GRIP=[
(138,0,.36,.45,2.1,.11,.1,0,0,.23,0,.1),
(143,.68,.01,.14,1.4,.07,.08,.02,.03,.74,0,-.09),
(146,.09,.44,.63,.5,.08,.22,.07,.11,.31,0,-.25),
(148,0,.28,.92,3.5,.29,.14,.03,.04,.38,0,-.24),
(150,.78,.04,.09,1.7,.02,.07,0,.01,.94,0,0),
(152,.55,.07,.29,2.3,.08,.11,.073,.038,.73,0,.1),
(154,0,.79,.57,.88,.14,.35,.96,1.,0,0,.13),
(155,0,.69,.67,1.,.14,.30,.81,.74,.03,0,.21),
(157,0,.17,.99,4.,.39,.1,.05,.072,.37,.15,.34),
(160,0,.13,1.112,5.8,.49,.01,.03,.067,.46,.26,.39),
(163,.36,.14,.46,.84,.06,.04,.10,.16,.51,0,.15),
(165,0,.81,.55,0.,.12,.37,.72,.83,.12,0,-.07),
(166,0,.87,.59,.3,.12,.39,.98,1.,0.,0,-.15),
(168,0,.34,1.06,3.16,.41,.11,.097,.091,.51,.13,-.32),
(172,0,.04,1.18,7.5,.58,.08,.014,.04,.69,.18,-.27),
(175,0,.26,.89,3.3,.27,.03,.08,.09,.28,0,.086),
(179,0,.09,1.18,6.3,.46,.13,.015,.024,.37,.02,.24),
(182,0,.02,1.17,7.7,.54,.02,.011,.025,.32,.07,.29),
(184,0,.09,1.14,5.44,.49,.12,.038,.84,.21,.22,.34),
(185,0,.1,1.18,5.1,.52,.12,.055,1.,.24,.30,.30),
(186,0,.19,1.,4.,.31,.19,.061,.69,.18,.13,.29),
(188,.21,.25,.46,.47,.11,.12,.08,.091,.33,0,-.27),
(190,.78,.05,.12,1.1,.06,.061,.018,.044,.85,0,-.08),
(193,.67,.03,.25,1.9,.06,.054,.01,.025,.79,0,-.14),
(195,.03,.31,.82,3.1,.29,.069,.07,.08,.4,.01,-.11),
(197,0,.12,.73,1.2,.09,.04,.04,.02,.17,0,.0),
(199,0,0,.44,0.,0,0,0,0,0,0,0)]
def gazes(seq):return [(*v,0.,0.,0.)for v in seq]
GRIP_LOOK=gazes([(138,.12,-.18),(144,.19,-.341),(146,-.04,-.12),(148,-.53,.06),(151,-.57,-.08),(154,-.52,-.33),(157,-.36,-.29),(159,-.23,.12),(162,-.09,.52),(165,.12,.56),(168,.23,.24),(170,.49,-.09),(175,.52,-.083),(178,.29,-.045),(183,.21,-.02),(186,.12,.05),(188,.05,.49),(191,.23,.56),(194,.19,.39),(196,.25,.05),(199,.02,.02)])
# Flight return. The heart is carried through 314. The crown drops onto the head on 306.
RETURN=[
(287,0,.17,.84,3.9,.4,.09,.04,.07,.44,.12,.17),
(290,.22,.14,.74,1.4,.17,.12,.01,.023,.63,0,-.17),
(293,.05,.31,.78,2.67,.21,.06,.11,.09,.37,.03,.19),
(296,0,.69,.49,.2,.09,.46,.67,.83,.12,0,.09),
(298,0,.8,.51,.54,.119,.51,1.,1.,0.,0,0),
(300,.26,.29,.53,1.7,.18,.13,.19,.23,.26,0,.14),
(302,0,.16,1.04,5.32,.46,.07,.047,.07,.42,.14,.29),
(304,.61,.08,.17,1.1,.13,.08,.032,.07,.78,0,.11),
(305,.87,.0,.08,1.,.02,.09,.19,.21,.63,0,.02),
(306,0,.75,.43,.0,.11,.37,.96,1.,0,0,-.22),
(307,0,.72,.56,.09,.13,.39,.65,.81,.09,0,-.28),
(309,0,.12,1.13,6.24,.48,.11,.021,.041,.47,.13,-.39),
(310,0,.04,1.15,6.3,.55,.05,.012,.031,.49,.16,-.346),
(311,0,.29,.89,2.4,.28,.09,.08,.065,.34,.02,-.12),
(313,.47,.29,.21,.41,.08,.55,.19,.27,.16,0,.18),
(314,.69,.11,.12,.8,.02,.47,.07,.11,.37,0,.19),
(315,.86,0,.07,1.58,.11,.16,.04,.05,.78,0,.03),
(317,.2,.11,.72,3.7,.34,.04,.39,.42,.26,.09,-.13),
(318,0,.04,1.07,7.2,.53,.03,.043,.05,.49,.13,-.26),
(320,0,.17,1.14,6.2,.39,.12,.05,.02,.53,.11,-.19),
(324,0,.23,.71,2.6,.25,.13,.05,.09,.43,.06,.07)]
RETURN_LOOK=gazes([(287,.21,.34),(291,.14,.48),(293,.28,.36),(296,.19,.27),(298,-.08,.13),(301,-.09,.017),(302,.24,-.17),(303,.44,-.19),(304,.13,.34),(305,-.06,.62),(306,-.07,.46),(307,.21,.14),(309,.48,.21),(310,.36,.094),(311,.15,.11),(313,.45,.22),(315,.56,.19),(317,.56,.26),(319,.53,.17),(321,.49,-.09),(324,.12,-.09)])

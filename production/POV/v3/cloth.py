"""Fitted waxed sleeve successor with doubled cut edge, thread ends and a ripstop lining."""
from anatomy import *
import bpy, math
rng=np.random.default_rng(7239)
def fabric():
 m=bpy.data.materials.new('Dark oiled field canvas / shell');m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links.new;b=N.get('Principled BSDF')
 b.inputs['IOR'].default_value=1.39
 b.inputs['Specular IOR Level'].default_value=.287
 b.inputs['Sheen Weight'].default_value=.029
 b.inputs['Coat Weight'].default_value=.048
 b.inputs['Coat Roughness'].default_value=.322
 col=N.new('ShaderNodeAttribute');col.attribute_name='Dermis'
 uv=N.new('ShaderNodeTexCoord').outputs['Object']
 def noise(scale,detail,distort=0,uv=uv):
  n=N.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Distortion'].default_value=distort
  L(uv,n.inputs[0]);return n.outputs[0]
 def remap(sock,lo,hi,a,z):
  node=N.new('ShaderNodeMapRange')
  for i,x in enumerate([lo,hi,a,z]):node.inputs[i+1].default_value=x
  L(sock,node.inputs[0]);return node.outputs[0]
 def mul(a,d):
  mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1;L(a,mix.inputs[1]);L(d,mix.inputs[2]);return mix.outputs[0]
 stretch=N.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY';L(uv,stretch.inputs[0]);stretch.inputs[1].default_value=(.49,1.92,.72)
 large=noise(.067,4.32,.42);wrinkle=noise(.315,3.04,.30,stretch.outputs[0]);cells=noise(2.26,2.74,.11)
 C=mul(col.outputs['Color'],remap(large,.31,.68,.652,1.45))
 C=mul(C,remap(wrinkle,.27,.79,.687,1.26));L(C,b.inputs['Base Color'])
 L(remap(wrinkle,.33,.68,.259,.609),b.inputs['Roughness'])
 L(remap(noise(.13,4),.35,.70,.01,.094),b.inputs['Coat Weight'])
 normal=None
 for img,d,r in [(wrinkle,.00081,.373),(cells,.00045,.419)]:
  bump=N.new('ShaderNodeBump');bump.inputs['Distance'].default_value=d;bump.inputs['Strength'].default_value=r
  L(img,bump.inputs['Height'])
  if normal:L(normal,bump.inputs['Normal'])
  normal=bump.outputs[0]
 L(normal,b.inputs['Normal']);L(normal,b.inputs['Coat Normal'])
 return m
def sleeve(shape):
 # The seam follows the visible tangent of the wrist. The upper hem folds under onto the liner.
 G=gauss;S=np.sin;C=np.cos
 M,J=280,421
 ang=np.arange(M)*2*pi/M
 ds=np.r_[8.,3.,1.2,.42,.01,.16,.69,1.12,1.75,2.31,3.,np.linspace(3.5,277,J)]
 roll=np.zeros_like(ds);roll[:9]=[-5.45,-3.69,-2.21,-1.61,-.87,-.36,-.10,.14,.08]
 a,d=np.meshgrid(ang,ds)
 edge=.51*S(7*a)+.30*S(12*a+1.3)+.13*C(28*a)+.123*S(57*a)
 edge+=1.26*S(2*a+1.4)+.43*S(3*a+3.1)+.74*S(4*a)-.50*C(8*a+.6)
 # Small tear above the seam, with one turned-out flap.
 edge+=3.8*G(a-1.29,.068)+1.56*G(a-1.54,.05)+1.86*G(a-2.34,.03)
 seam=34*(a-1.47)-.143*d-.26*S(d*.18)-.13*C(.88*d)
 bind=-.798*G(seam,.452)+.748*G(seam+1.39,.82)+.32*G(seam-1.4,.77)
 bind+=-.364*G(seam+3.7,.41)-.416*G(seam-3.41,.51)
 bind+=1.16*G(d-.93,.97)-.42*G(d-3.,.46)+.65*G(d-7.44,1.38)-.66*G(d-9.71,.72)
 # Gather down the side nearest the rope, then flatten out across the extensor muscles.
 puff=np.zeros_like(seam)
 for j in range(37):
  phi=rng.uniform(0,pi*2);envelope=rng.uniform(.18,.63);q=rng.uniform(7,218)
  dx=(a-phi+pi)%(2*pi)-pi
  k=G(dx,envelope)
  w=rng.uniform(.82,3.1);amp=rng.uniform(.56,2.46)
  g=d-q-rng.uniform(3.9,11.1)*S(dx*rng.uniform(1.16,2.71))-rng.uniform(-7.2,8.3)*S(1.28*dx)-.49*S(7.45*dx+j)
  puff+=amp*k*(G(g,w)-.704*G(g+1.71*w,.586*w))
 # Long fibres pinch at the cuff. Keep the circumference continuous.
 g=17*a+1.88*S(3*a)+.047*d
 puff+=.883*(.625*S(g)+.426*C(2.4*0+2*g))*(G(d-5.,9.44)+.25*G(d-122.,96.3))
 puff+=1.268*S(5.*a-.048*d)+.875*S(8.*a+.029*d+.71*C(3.*a))+.44*C(a*10.+.093*d)
 puff+=.214*C(a*16-.834*d+1.46*S(a*2))+.116*S(a*32.+d*.427+.74*S(a*5.))
 adv=d+edge*G(d,26.3)+4.46*C(a-.13)-3.23*S(a)
 radius=roll[:,None]+bind+.763*puff
 X=-57.98-adv*.326+(30.95+.104*adv+radius-1.06*G(d,18.2))*C(a)
 Z=33.1+adv*.355+(36.9+.104*adv+radius-1.28*G(d,18.1))*S(a)
 Y=-95.73-adv
 pts=np.stack([X,Y,Z],-1)
 k=np.arange(pts.shape[0]*M).reshape(-1,M)
 faces=np.stack([k[:-1],np.roll(k,-1,axis=1)[:-1],np.roll(k,-1,axis=1)[1:],k[1:]],-1).reshape(-1,4)
 m=fabric()
 # Edge burnish, seam abrasion and dried mineral residues.
 col=np.ones_like(pts)*np.array([.0105,.0135,.017])
 wear=1.+.182*np.maximum(0,puff)+.646*G(seam+1.25,1.1)+.32*G(seam-1.8,1.55)+.39*G(d-1.,.79)-.474*G(seam,.57)-.39*G(d-9.8,.58)
 col*=wear[:,:,None]
 col[:3]*=.31
 o=shape('05 / Waxed flight sleeve',pts.reshape(-1,3),faces,m,col.reshape(-1,3))
 # Hairline silver fibres and hand stitching catch the edge light.
 strands=[];sizes=[];tints=[]
 def fiber(points,rad,color):
  strands.append(np.array(points));sizes.append(rad);tints.append(np.asarray(color))
 for k in range(0,M,5):
  if rng.uniform()>.915:continue
  p=np.array([pts[10,(k+q)%M] for q in range(5)])
  p[:,[0,2]]+=np.stack([np.cos(ang[(k+np.arange(5))%M]),np.sin(ang[(k+np.arange(5))%M])],1)*(np.array([-.19,.13,.18,.13,-.13])[:,None])
  fiber(p,.154,[.059,.048,.033])
 for j in range(84):
  k=rng.integers(M);r=rng.uniform(.051,.135);pt=pts[5,k]
  v=unit(pts[5,(k+1)%M]-pt);radial=np.array([C(ang[k]),0,S(ang[k])])
  far=rng.uniform(.48,2.68)*(1.85 if 1.20<ang[k]<1.8 else 1.)
  offset=rng.uniform(-2.14,2.14)
  p=np.array([pt+v*(offset*t+.62*sin(t*3.54))+radial*(.84*sin(t*3.18)+.31*t)+[0,far*(.8*t+.48*sin(2.71*t)),0]for t in np.linspace(0.,1.,7)])
  fiber(p,r,np.array([.044,.040,.033])*rng.uniform(.49,1.46))
 # Batch into one mesh, so the cuff animation never separates from its stitches.
 U=[];F=[];A=[]
 for line,rgbRad,c in zip(strands,sizes,tints):
  start=len(U)
  T=np.gradient(line,axis=0);T/=np.maximum(.00001,np.linalg.norm(T,axis=1)[:,None])
  B=np.cross(T,[0,0,1]);B/=np.maximum(.00001,np.linalg.norm(B,axis=1)[:,None]);H=np.cross(T,B)
  for j in range(len(T)):
   for l in range(5):
    a=l*2*pi/5
    U.append(line[j]+rgbRad*(B[j]*cos(a)+H[j]*sin(a)))
    A.append(c)
    if j:
     u=start+j*5+l;v=start+j*5+(l+1)%5;F.append([u-5,v-5,v,u])
 threads=shape('05 / Hem abrasion and linen',np.array(U),np.array(F),m,np.array(A))
 return o,threads

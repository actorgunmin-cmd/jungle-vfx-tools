"""Soft-tissue deformation under suspension load. Parent transforms remain in source space."""
from anatomy import *
import math
indices=[*range(72,100),*range(260,288)]
def response(i):
 r=(.23,.71,1.,.42,.084)[i%5] if i<275 else 0.
 # The wrist absorbs body weight in a smooth arc then turns during the drop.
 if i<200:
  strength=.36+.33*gauss(i-79.,5.3)+.21*r-.18*gauss(i-91.,3.1)
  position=.37+.29*cos(.255*i)+.14*gauss(i-89.,4.5)
  angle=21.76+1.04*sin(.23*i+.45)-.27*r
 else:
  strength=.47+.12*r+.384*gauss(i-277.,5.6)
  position=.12+.85*smooth((i-263.)/14.)-.16*smooth((i-279.)/6.)
  angle=20.86+3.48*smooth((i-267.)/12.)-.28*r+.39*sin(.26*i)
 return float(strength),float(position),float(angle)
def deform(o):
 co=np.empty((len(o.data.vertices),3),'f')
 o.data.vertices.foreach_get('co',co.ravel())
 x,y,z=co.T
 G=gauss
 length=np.maximum(np.hypot(x,z),.001)
 outside=smooth((length-16.8)/8.31)
 squeeze=np.zeros_like(co);adjust=np.zeros_like(co)
 # Preserve the no-slip contact at the cable core. The distal segments travel as one with the plates.
 skin=G(y,38.)*outside
 thumb=smooth((z-32.)/6.)*smooth((y+8.)/14.)*smooth((x+33.)/16.)
 finger=G(y+11.3,31.)*smooth((z+5.)/17.)*smooth((x+21.)/13.)*(1.-thumb)
 closeness=.685*thumb+.573*finger+.182*skin
 squeeze[:,0]=-x/length*outside*closeness
 squeeze[:,2]=-z/length*outside*closeness+.26*G(x+39.,9.)*G(z-38.,9.)*G(y+12.,18.)
 squeeze[:,1]=-.31*thumb-.021*y*skin*smooth((x+25.)/22.)
 # A tendon-tightening response at the wrist, not a rigid fist translation.
 squeeze[:,2]+=.465*G(x+45.-.27*(y+64.),3.3)*G(y+56,24.)*G(z-48.,13.)
 squeeze[:,0]-=.418*G(x+51.,9.5)*G(y+14.,29.)*G(z-31.,17.)
 adjust[:,0]=1.114*thumb-.358*finger*outside-.476*G(x+19.,17.)*G(y-15.,14.)*G(z-39.,15.)
 adjust[:,1]=-1.136*thumb+.495*finger*outside+.22*skin
 adjust[:,2]=-.548*thumb+.33*finger*outside
 o.shape_key_add(name='Rest')
 for n,(label,delta)in enumerate([('Load / pad pressure',squeeze),('Thumb / purchase',adjust)]):
  key=o.shape_key_add(name=label,from_mix=False)
  key.data.foreach_set('co',(co+delta).ravel())
  for i in indices:
   key.value=response(i)[n];key.keyframe_insert('value',frame=i+1)
def tilt(o):
 for i in indices:
  o.rotation_euler.y=math.radians(response(i)[2])
  o.keyframe_insert('rotation_euler',index=1,frame=i+1)

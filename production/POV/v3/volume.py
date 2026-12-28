"""Compile the contact volumes and palmar structures to a watertight rest mesh."""
from pathlib import Path
import sys,os,time
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'scratch/deps'))
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.interpolate import PchipInterpolator
from anatomy import *
clock=time.monotonic()
def stamp(msg):print(msg,round(time.monotonic()-clock,2),flush=True)
step=float(sys.argv[1]) if len(sys.argv)>1 else .44
corner=np.array([-105,-145,-52],'f')
limit=np.array([47,56,83],'f')
dims=tuple(np.ceil((limit-corner)/step).astype(int))
field=np.full(dims,22.,'f')
def region(lo,hi):
 l=np.maximum(0,((np.array(lo)-corner)/step).astype(int))
 h=np.minimum(dims,((np.array(hi)-corner)/step).astype(int))
 sel=tuple(slice(a,b)for a,b in zip(l,h))
 return sel,tuple(p.reshape([-1 if i==k else 1 for i in range(3)]) for k,p in enumerate([corner[j]+step*np.arange(l[j],h[j],dtype='f') for j in range(3)]))
def ellipse(P,center,Z,D,X=(0,1,0),exp=2):
 # Local axes are lateral, bone length, and depth.
 T=unit(Z)
 N=unit(np.cross(X,T))
 G=box(center,axes(T,N))
 u,v,w=local(G,*P)
 if exp==2:return (np.sqrt((u/D[0])**2+(v/D[1])**2+(w/D[2])**2)-1.)*min(D)
 return ((np.abs(u/D[0])**exp+np.abs(v/D[1])**exp+np.abs(w/D[2])**exp)**(1./exp)-1.)*min(D)
def link(P,a,b,w,depth,extra,X=(0,1,0),ex=2.7):
 a=np.asarray(a,'f');b=np.asarray(b,'f')
 return ellipse(P,(a+b)*.5,b-a,(w,np.linalg.norm(b-a)*.5+extra,depth),X,ex)
def addshape(lo,hi,fn,width,touch=False):
 sel,P=region(lo,hi)
 x,y,z=P;other=field[sel];shape=fn(P).astype('f')
 if not touch:np.copyto(other,smin(other,shape,width))
 else:
  # Finger pads compress on both sides of the tissue contact, leaving a crease.
  # At the metacarpals the same surfaces blend into the palm without a cut.
  gap=max(.68,1.63*step)
  fused=smin(other,shape,width)
  seam=.5*(gap-np.abs(other-shape))
  split=smax(np.minimum(shape,other),seam,.58)
  if touch=='finger':w=smooth((x+18)*.0625+.65*smooth((z+10)/18))
  else:w=smooth((x+23)/11.)
  np.copyto(other,fused+(split-fused)*w)
def palm(P):
 x,y,z=P
 # Axis sweeps through the flexed wrist. The radial/ulnar and palmar width
 # change at different rates, avoiding a spherical joint at the carpus.
 profile=np.array([[-144,-70,49,29,33],[-125,-65,45,28,31.8],[-95,-59,33,26.2,31.7],[-73,-51,24.5,22.1,30.],[-59,-46.8,16.4,20.8,31.3],[-47,-44,9.7,19.9,33.7],[-35,-41.1,4.8,19.5,35.2],[-18,-38.1,-1.9,18.4,37.9],[2,-35.9,-4.1,17.85,38.],[17,-32.,-6.,16.9,33.],[27,-29.,-9.,15.9,29.4],[34,-27,-13.,14,20.9],[40,-24,-16.,9.,13.],[45,-22,-17.,.5,1.]])
 cx,cz,rx,rz=PchipInterpolator(profile[:,0],profile[:,1:],axis=0)(np.clip(y,-144,45)).astype('f').transpose(3,0,1,2)
 ang=np.clip(-.088+.17*(y+2)/76,-.26,.036)
 X=(x-cx)*np.cos(ang)+(z-cz)*np.sin(ang)
 Z=(z-cz)*np.cos(ang)-(x-cx)*np.sin(ang)
 D=(np.sqrt((X/rx)**2+(Z/rz)**2)-1.)*rx
 D=smax(D,y-44.6,2.7)
 D=smax(D,-136-y,5.)
 D=smin(D,ellipse(P,(-35.8,-13,20.1),(.31,.79,.42),(16.83,36.8,18.1),(1,0,0)),9.3)
 D=smin(D,ellipse(P,(-25.5,-22,-18.),(.30,.81,-.62),(17.6,29.4,17.5),(1,0,0)),6.8)
 D=smin(D,ellipse(P,(-25.,10.,-23.),(.17,.98,-.08),(14.7,36,15.),(1,0,0)),8.5)
 return D
addshape((-104,-144,-50),(4,52,82),palm,7.)
stamp('palm')
def digit(j,P):
 x,y,z=P
 A,B,C,D,T,N,w,r,L,H=digits[j]
 A,B,C,D=map(lambda p:np.array(p,'f'),(A,B,C,D))
 G=nails[j];U,T,N=G[1]
 if j!=4:
  roll=unit([1,0,.06])
  # Base, shaft and interphalangeal heads. The phalanx ends are wider and more angular.
  f=ellipse(P,A,roll,(w*1.32,w*1.42,w*1.21))
  f=smin(f,link(P,A,B,w*1.03,w*1.035,6.8,ex=2.5),3.8)
  f=smin(f,ellipse(P,B,unit(C-A),(w*1.017,w*1.265,w*1.067)),3.7)
  f=smin(f,link(P,B,C,w*.92,w*.804,5.26,ex=2.32),2.94)
  joint=ellipse(P,C,unit(D-B),(w*.967,w*1.15,w*.993))
  f=smin(f,joint,3.1)
  # Broad, compressed central pads inside the grip.
  q=(B+C)*.5;q[0]-=2.16
  f=smin(f,ellipse(P,q,unit(C-B),(w*.994,w*1.41,w*.921)),3.35)
  f=smin(f,link(P,C,D,w*.847,w*.788,4.,ex=2.55),2.7)
 else:
  # Oblique opposition across the index finger, not a parallel fifth digit.
  f=link(P,A,B,w*1.14,w*1.37,9.,X=(1,0,0),ex=2.43)
  f=smin(f,ellipse(P,B,unit(C-A),(w*1.115,w*1.46,w*1.19)),6.5)
  f=smin(f,link(P,B,C,w*.957,w*.899,6.,ex=2.35),4.4)
  f=smin(f,ellipse(P,C,unit(D-B),(w*.97,w*1.15,w*.987)),3.1)
  f=smin(f,link(P,C,D,w*.922,w*.924,4.,ex=2.43),2.4)
 # A compressible palmar pad, sculpted nail bed, curved paronychial folds.
 u,t,n=local(G,*P)
 flank=u+.067*(t+.41)*cos(.61+1.17*j)+.247*np.sin(.253*t+j*.91)
 shift=t+.52+.28*np.sin(u*.294+j*.7)+.037*u
 pad=((np.abs(flank/(w*(.914+.019*cos(j*1.6))))**2.21+np.abs(shift/(L*(.894+.025*sin(1.45*j))))**2.79+np.abs((n+1.23)/(w*.984))**2.14)**.41-1.)*w*.91
 f=smin(f,pad,2.75)
 floor=nail_height(j,u,t)
 edge=plate_edge(j,u,t).astype('f')
 # Compact the pad against the plate. Faintly swell the epidermis along each edge.
 climit=n-floor+.024+.054*gauss(edge,.244)-.151*gauss(edge-.77,.648)
 climit-=.049*np.maximum(np.abs(u)-w,0.)**2+.046*np.maximum(-t-.42*L,0.)**2
 climit-=.022*np.maximum(t-.41*L,0.)**2
 ztop=smax(f,climit,.7)
 f+=smooth((12.-np.maximum(np.abs(u)-w,np.abs(t)-.5*L))/8.0)*(ztop-f)
 return f
for j in range(4):
 y=digits[j][1][1]
 addshape((-40,y-25.,-45.),(46.,y+22.,45.),lambda P:digit(j,P),5.0,'finger')
 stamp('digit '+str(j))
addshape((-61,-56,-4),(36,52,70),lambda P:digit(4,P),8.0,'thumb')
stamp('opposition')
sel,(x,y,z)=region((-22,-72,-22),(22,53,22))
# Pressure fit to braid envelope, including the alternate over and under strands.
r=np.sqrt(x*x+z*z)
a=np.arctan2(z,x)
weave=.22*np.cos(10*a+.357*y)*np.cos(.16*y)
g=field[sel];g[:]=smax(g,16.91+weave-r,1.6)
# Filter below display sampling to prevent faceted highlights while keeping the folds.
gaussian_filter(field,.49,output=field)
stamp('joined')
V,Fc,N,_=marching_cubes(field,level=0.,gradient_direction='ascent',allow_degenerate=True)
V=V*step+corner;N=-N
if np.sum(np.cross(V[Fc[:3000,1]]-V[Fc[:3000,0]],V[Fc[:3000,2]]-V[Fc[:3000,0]])*N[Fc[:3000,0]])<0:Fc=Fc[:,::-1]
stamp((len(V),len(Fc)))
np.savez(R/'scratch/base.npz',V=V,F=Fc,N=N)

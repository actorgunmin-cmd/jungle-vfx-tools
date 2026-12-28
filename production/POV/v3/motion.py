"""Camera-local animation. Input 0-based plate index. Blender frame = i+1."""
import numpy as np
from math import sin,cos,radians
from pathlib import Path
from csv import writer
R=Path(__file__).resolve().parent
indices=[*range(72,100),*range(260,288)]
focal=1920*28/36
def norm(v):return v/np.linalg.norm(v)
def proj(v):return np.array([960+focal*v[0]/-v[2],540-focal*v[1]/-v[2]])
def point(x,y,d):return np.array([(x-960)/focal*d,(540-y)/focal*d,-d])
def axes(z,roll):
 z=norm(np.array(z))
 x=norm(np.cross([0.,1.,0.],z));y=np.cross(z,x)
 return np.stack([x*cos(roll)+y*sin(roll),y*cos(roll)-x*sin(roll),z],axis=1)
def pose(i):
 second=i>=200;k=i-(260 if second else 72)
 t=k/27
 kick=[.62,1.,.43,.08,-.045][i%5]
 sway=sin(k*.207+1.32*second)
 x=1017+(66*cos(t*3.14)-23*sway if second else -58*cos(t*3.14)+16*sway)+6*sin(k*.45)+5*kick
 y=620+16*sin(t*5.6+.3+2.5*second)+7*cos(k*.29)-29*kick
 depth=1.056+.018*cos(.18*k)-.025*kick
 muzzle=point(x,y,depth)
 aim=point(794+(x-1010)*1.83,408+(y-606)*1.33-17*kick,depth+1.62)
 gun=axes(muzzle-aim,radians(-8.2+3.2*sway+1.9*kick))
 grip=point(250+29*sin(k*.13+second*2.1)+2*kick,353+20*cos(k*.17)+4*kick,.488+.013*sin(k*.14))
 palm=axes([.035,.014,1],radians(-7-4*sin(k*.157+second)))
 return muzzle,gun,grip,palm
def export():
 with open(R/'track.csv','w',newline='') as f:
  w=writer(f);w.writerow('i x y aim_x aim_y cx cy cz dx dy dz diameter_px fire'.split())
  for i in indices:
   m,q,*_=pose(i);d=-q[:,2]
   w.writerow([i,*np.round(proj(m),4),*np.round(proj(m+d*1.65),4),*np.round(m,7),*np.round(d,7),round(.042*focal/-m[2],4),int(i%5==0)])
if __name__=='__main__':export()

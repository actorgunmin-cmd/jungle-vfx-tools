from source import *
def reset(i):
 a=cv.imread(str(base/f'{i}.png'),-1)
 alpha=a[:,:,3].astype(float)/255.
 x,y=mapping(prev[i]);valid=(x>=1)&(x<=1918)&(y>=1)&(y<=1078)
 return a[:,:,:3],alpha,valid
def fit(i):
 rgb,a,valid=reset(i)
 sel=(nx[0]>=-99)&(nx[0]<=-30)
 s=nx[0,sel]; v=ny[42:183,0].astype(float)
 g=a[42:183,sel]
 mass=g.sum(0)
 middle=(g*v[:,None]).sum(0)/(mass+.001)
 ok=(mass>=28)&(mass<90)&(np.abs(middle)<18)&(g[0]<.09)&(g[-1]<.09)&(valid[42,sel])&(valid[182,sel])
 if ok.sum()<12:return np.array([0,0,0,0,0])
 x=s[ok];z=middle[ok]
 wt=np.ones(len(x))
 for k in range(3):
  h,b=np.polyfit(x,z,1,w=wt)
  e=z-h*x-b
  wt=1./(1.+(e/2.5)**2)
 return np.array([np.degrees(np.arctan(h)),b,np.median(abs(e)),len(x),np.median(mass[ok])])
def end(i):
 rgb,a,valid=reset(i)
 a=a[92:133,255:368]
 ok=valid[92:133,255:368]
 t=np.arange(-45,68)
 # Local forward border of projected rim at the level of the aperture.
 nz=[]
 for cutoff in [.21,.40,.51]:
  visible=(a>cutoff)&ok
  edge=t[-1]-np.argmax(visible[:,::-1],axis=1)
  edge[~visible.any(axis=1)]=-45
  trusted=(edge<51)&(edge>=-9)&ok[:,-1]
  nz.append(np.median(edge[trusted]) if trusted.sum()>=7 else np.nan)
 return np.array(nz)
if __name__=='__main__':
 r=[]
 for i in range(280):
  z=np.r_[fit(i),end(i)]
  r.append(z)
  if prev[i,5] or i in [25,45,65,85,88,91,95,122,135,168,223,275]:print(i,' '.join([f'{c:.1f}' for c in z]))
 np.save('fits.npy',np.array(r))

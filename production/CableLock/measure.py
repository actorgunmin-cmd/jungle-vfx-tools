from masks import *
import time
from scipy.ndimage import gaussian_filter1d as gf
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
cam=np.loadtxt('../Camera/camera_360.csv',delimiter=',',skiprows=1)
def raw(i):return cv.imread(f'../Cable/cache/{i}.png')
def grid(i,c):
 return (c-anchor(i)+S).astype('f')[:,None]
def warp(a,u):
 return cv.remap(a,u,np.broadcast_to(Y,u.shape),cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
def measure(i):
 c,w,m=maskraw(i)
 b,g,r=cv.split(raw(i).astype('f'))
 # Opponent color separates rope from saturated green backing; luma in dark cloth regions.
 screen=sat((g-r-1)/45)
 signal=(.65*r+.35*g)*(1-screen)-screen*86
 signal=cv.GaussianBlur(signal,(5,7),1.3,sigmaY=2.)
 # Estimate subpixel lateral position by matching measured chroma/luma falls along edges.
 diff=cv.Sobel(signal,cv.CV_32F,1,0,ksize=3)*.125
 hits=[]
 for side in (-1,1):
  x0=grid(i,c)+w.astype('f')[:,None]*.5*side
  off=np.arange(-12,13,dtype='f')[None,:]
  response=warp(diff,x0+off)*(-side)
  hit=warp(m.astype('f'),x0-3*side).ravel()
  strength=np.maximum(0,response-2.25)**2*np.exp(-(off/9.5)**2)
  best=off[0,np.argmax(strength,axis=1)][:,None]
  weights=strength*np.exp(-((off-best)/4.)**2)
  xx=np.sum(off*weights,axis=1)/np.maximum(.001,np.sum(weights,axis=1))
  conf=sat((np.sqrt(strength.max(axis=1))-2)/16.)*hit
  hits.append((xx,conf))
 (l,wl),(r,wr)=hits
 # Separate fitted width (only two-sided observations) from translation.
 wc=wl*wr
 dw=gf(wc*np.clip(r-l,-5,5),37)/(.12+gf(wc,37))
 dx=((l+dw*.5)*wl+(r-dw*.5)*wr)
 offset=gf(dx,14)/(.115+gf(wl+wr,14))
 nc=c+offset
 nw=w+dw
 return np.array((nc,nw,l,wl,r,wr,c,w),dtype='f')
def observe(i):
 c,w=obs[i,:2]
 image=raw(i)
 b,g,r=cv.split(image.astype('f'))
 gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
 m=maskraw(i)[-1]
 xx=grid(i,c)+np.arange(-84,45,dtype='f')[None,:]
 vivid=((r>g+2)&(r>b+7)&(r>52)).astype('f')
 g=warp(gray,xx)
 ok=warp(m.astype('f')*vivid,xx)
 ok=cv.blur(ok,(5,9))
 gblur=cv.GaussianBlur(g,(0,0),1.35)
 high=gblur.astype('f')-cv.GaussianBlur(gblur,(1,0),0,sigmaY=7.)
 return g,ok,high
def pairs(a,b,i,j,guess):
 gray,valid,high=a
 other,tvalid,ohigh=b
 # Rectified interior patches. Restrict horizontal search to prevent helix aperture ambiguity.
 p=[]
 for v in range(48,1050,31):
  for u in (74,84,94):
   if valid[v-19:v+20,u-4:u+5].mean()<.80:continue
   g=int(round(guess(v)));win=9
   if v+g<30 or v+g>1049:continue
   a0=high[v-21:v+22,u-5:u+6]
   if np.std(a0)<2.3:continue
   a1=ohigh[v+g-21-win:v+g+22+win,u-8:u+9]
   score=cv.matchTemplate(a1,a0,cv.TM_CCOEFF_NORMED)
   if score.max()<.53:continue
   corr=score-.009*(np.arange(-3,4)[None,:])**2-.00085*np.arange(-win,win+1)[:,None]**2
   y0,x0=np.unravel_index(np.argmax(corr),corr.shape)
   if y0 in (0,2*win):continue
   if tvalid[v+g+y0-win-19:v+g+y0-win+20,u-4:u+5].mean()<.74:continue
   def peak(z,k):
    if 0<k<len(z)-1:
     return .5*(z[k+1]-z[k-1])/np.maximum(.001,2*z[k]-z[k-1]-z[k+1])
    return 0.
   sy=peak(corr[:,x0],y0);sx=peak(corr[y0,:],x0)
   xd=x0-3+sx
   dy=g+y0-win+sy
   # Independently measure exact vertical phase at x=constant for comparison.
   yc=np.argmax(corr[:,3]);yc=yc+peak(corr[:,3],yc)
   p.append([i,j,v,u-84,dy,xd,float(score[y0,x0]),g+yc-win,float(np.std(a0))])
 return p
def serial(k=1,coarse=None):
 from collections import deque
 buf=deque(maxlen=k+1); data=[]
 for j in range(360):
  buf.append(observe(j))
  if j<k:continue
  i=j-k
  if coarse is None:guess=lambda y:cam[j,9]-cam[i,9]
  else:guess=lambda y:np.sum(coarse[i:j,0]+(y-540)/540*coarse[i:j,1])
  data.extend(pairs(buf[0],buf[-1],i,j,guess))
 np.save(f'pairs{k}.npy',np.array(data))
if __name__=='__main__':
 t=time.time()
 with ThreadPoolExecutor(3) as pool:obs=np.array(list(pool.map(measure,range(360))))
 np.save('obs.npy',obs);np.save('center.npy',obs[:,:2])
 print('obs',time.time()-t,flush=True)
 serial();print('flow',time.time()-t)
else:obs=np.load('obs.npy') if Path('obs.npy').is_file() else None

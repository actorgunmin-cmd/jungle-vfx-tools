from pathlib import Path
import numpy as np,cv2 as cv,csv
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
prev=np.loadtxt('../MuzzleTrack/track.csv',delimiter=',',skiprows=1)
base=Path('native');base.mkdir(exist_ok=True)
nx,ny=np.meshgrid(np.arange(-300,135,dtype='f'),np.arange(-112,113,dtype='f'))
def full(i):
 im=cv.imread(f'../Roto/rgba/{i:04d}.png',-1)
 assert im is not None and im.shape==(1080,1920,4)
 return im
def mapping(row):
 x,y,u,v=row[1:5].astype('f')
 return x+nx*u-ny*v,y+nx*v+ny*u
def roi(i):
 im=full(i)
 if i<=279:
  x,y=mapping(prev[i]);a=cv.remap(im,x,y,cv.INTER_LINEAR)
  cv.imwrite(str(base/f'{i}.png'),a,[16,1])
 if i%12==0 or i in [44,65,67,82,86,87,88,91,93,95,114,115,116,117,121,122,135,136,137,138,139,140,141,142,143,144,145,146,147,167,168,224,229,230,231,232,233,234,235,236,237,238,239,274,275,276]:
  im=cv.resize(im,(480,270),interpolation=cv.INTER_AREA);a=im[:,:,3:4].astype('f')/255
  im=np.uint8(im[:,:,:3]*a+np.array([43,31,18])*(1-a))
  x,y,u,v=prev[i,1:5];p=(round(x/4),round(y/4))
  cv.circle(im,p,7,(0,0,252),1,16)
  cv.line(im,p,(round(x/4-65*u),round(y/4-65*v)),(0,200,255),1,16)
  cv.putText(im,str(i),(4,24),0,.7,(255,255,255),1,16)
  return im
def rip(i):
 im=cv.imread(str(base/f'{i}.png'),-1)
 alpha=im[:,:,3:4].astype('f')/255
 x,y=mapping(prev[i]);ok=(x>=0)&(x<1920)&(y>=0)&(y<1080)
 pic=np.uint8(im[:,:,:3]*alpha+np.array([77,43,31])*(1-alpha))
 pic[~ok]=0
 return pic
def tiles(i):
 pic=rip(i)
 cv.line(pic,(0,112),(262,112),(75,165,85),1,16)
 cv.line(pic,(300,76),(300,99),(0,66,250),1,16)
 cv.line(pic,(300,125),(300,156),(0,66,250),1,16)
 cv.line(pic,(298,112),(302,112),(0,66,250),1,16)
 cv.putText(pic,str(i),(80,54),0,.51,(255,245,230),1,16)
 return pic[32:192,50:380]
def panel(ids,name,n=5):
 parts=[tiles(i) for i in ids]
 while len(parts)%n:parts.append(np.zeros_like(parts[0]))
 cv.imwrite(name+'.jpg',np.vstack([np.hstack(parts[i:i+n]) for i in range(0,len(parts),n)]),[1,96])
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:
  shots=[p for p in pool.map(roi,range(360)) if p is not None]
 while len(shots)%12:shots.append(np.zeros_like(shots[0]))
 for k in range(0,len(shots),12):cv.imwrite(f'full{k}.jpg',np.vstack([np.hstack(shots[i:i+3]) for i in range(k,k+12,3)]),[1,96])
 for a,b in [(20,47),(64,96),(96,125),(135,169),(221,245),(245,277)]:panel(list(range(a,b+1)),f'barrel{a}')

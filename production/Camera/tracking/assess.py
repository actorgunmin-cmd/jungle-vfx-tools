import numpy as np
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
with np.load('detections.npz') as bank: A=[bank['arr_'+str(i)] for i in range(360)]
# Rough motion seeds at 10-frame intervals (last at 359) and manually identified first-pass feature clusters.
K=np.array([[-176,27],[-136,8],[-71,-4],[-25,-10],[8,-14],[30,-12],[20,-10],[86,-10],[182,-8],[256,0],[374,-2],[454,-14],[514,-14],[510,4],[524,28],[528,28],[344,18],[194,0],[0,0],[-116,-4],[-292,-20],[-544,-28],[-830,-60],[-984,-50],[-1142,-74],[-1100,-160],[-1080,-180],[-1102,-145],[-914,-155],[-650,-140],[-430,-167],[-98,-202],[-148,-222],[-390,-222],[-498,-214],[-565,-214],[-614,-207]],float)
d=np.array([np.interp(np.arange(360),np.minimum(359,np.arange(37)*10),j) for j in K.T]).T
P=np.array([[234,562],[381,943],[1530,882],[1378,152],[1606,506],[1906,938],[1478,908],[734,236],[550,932],[1338,784],[1213,914],[952,237],[810,530],[2300,952],[2100,984],[1335,1202],[2990,1240],[1000,922],[1003,1184],[805,952]])
def assign(P,d,thr=40):
 out=np.full((360,len(P),2),np.nan)
 for f,a in enumerate(A):
  # ignore top-bottom/side trims
  a=a[(a[:,0]>4)&(a[:,0]<1916)&(a[:,1]>4)&(a[:,1]<1076)]
  if not len(a):continue
  D=a[:,None,:2]-P-d[f]
  g=np.linalg.norm(D,axis=-1)
  ids=g.argmin(axis=0)
  ok=g.min(axis=0)<thr
  out[f,ok]=a[ids[ok],:2]
 return out
def iterate(P,d):
 for thr in [60,40,35,35]:
  X=assign(P,d,thr)
  d2=np.nanmedian(X-P,axis=1)
  ok=np.isfinite(d2[:,0])
  d=np.stack([np.interp(np.arange(360),np.where(ok)[0],j[ok]) for j in d2.T],1)
  d-=d[180].copy()
  P=np.nanmedian(X-d[:,None,:],axis=0)
 return X,d,P
X,d,P=iterate(P,d)

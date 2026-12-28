from fit import *
def original(i):
 f=cv.imread(str(base/f'raw{i}.png')).astype('f')
 r=prev[i];x,y=mapping(r)
 x-=round(r[1])-160;y-=round(r[2])-122
 rgb=cv.remap(f,x,y,cv.INTER_LINEAR)
 b,g,r=cv.split(rgb)
 # Background in raw varies with exposure. Estimate from local high-greenness flank.
 ok=((x>1)&(x<318)&(y>1)&(y<242))&(g>10)
 chroma=g-r
 best=np.percentile(chroma[ok],92)
 if best<44: return [0]*6
 imp=np.clip((best-chroma)/max(40.,best+4),0,1)
 # Suppress foreground hardware and neighboring grip/rope.
 mass=imp[43:182,199:264].sum(0)
 obs=imp[43:182,199:264]*ny[43:182,199:264]
 v=obs.sum(0)/np.maximum(mass,.01)
 t=nx[0,199:264]
 allowed=(mass>28)&(mass<87)&(np.abs(v)<23)&(imp[43,199:264]<.14)&(imp[181,199:264]<.14)&np.all(ok[43:182,199:264],axis=0)
 use=allowed.sum()
 if use>12:
  wt=np.ones(use)
  for _ in range(4):
   h,c=np.polyfit(t[allowed],v[allowed],1,w=wt)
   e=v[allowed]-c-t[allowed]*h
   wt=1/(1+(e/1.45)**2)
  return [np.degrees(np.arctan(h)),c,np.median(abs(e)),use,np.median(mass[allowed]),best]
 return [0,0,0,0,0,best]
def endpoint(i):
 rgb,a,v=reset(i)
 # Positive normal side of rectified barrel (upper side in left-facing views).
 edge=a[112:178,165:267]
 yy=np.arange(len(edge))
 pred=np.where(edge>.48,yy[:,None],0).max(0)
 return [np.median(pred[j:j+21]) for j in range(0,100,20)]
if __name__=='__main__':
 from keyframes import ids
 table=np.zeros((360,6))
 af=np.load('fits.npy')
 for i in ids:
  table[i]=original(i)
  if i<29 or 65<=i<=68 or 71<=i<=76 or 80<=i<=97 or 114<=i<=122 or 135<=i<=152 or 229<=i<=245 or i>=271:
   print(i,'rot',np.round(af[i,:2],1),'orig',np.round(table[i,:4],1),'lip',np.round(endpoint(i),1))
 np.save('color.npy',table)

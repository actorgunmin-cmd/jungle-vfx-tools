from measure import *
def vel(i,j,band):
 a=raw(i); b=raw(j)
 ag=cv.cvtColor(a,cv.COLOR_BGR2GRAY);bg=cv.cvtColor(b,cv.COLOR_BGR2GRAY)
 # strip image retains actor movement but is de-rolled by tracking anchor x.
 c=grid(i,obs[i,0])
 u=np.arange(240)[None,:]-c
 lock=(abs(u)<15)&(maskraw(i)[2]>.9)
 zones=[(u<-29)&(u>-100)&(Y<360),lock, (u>30)&(Y<360)]
 rec=[]
 for z in zones:
  pts=cv.goodFeaturesToTrack(ag,230,.005,5,mask=np.uint8(255*z),blockSize=5)
  if pts is None:rec.append([0,np.nan,np.nan]);continue
  q,s,_=cv.calcOpticalFlowPyrLK(ag,bg,pts,None,winSize=(19,25),maxLevel=3)
  r,t,_=cv.calcOpticalFlowPyrLK(bg,ag,q,None,winSize=(19,25),maxLevel=3)
  keep=(np.linalg.norm(r-pts,axis=2)[:,0]<1)&(s[:,0]>0)&(t[:,0]>0)
  if not np.any(keep):rec.append([0,np.nan,np.nan]);continue
  dst=q[keep,0]-pts[keep,0]
  rec.append([len(dst),*np.median(dst,axis=0)])
 return np.array(rec)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:d=np.array(list(pool.map(lambda i:vel(i,i+1,0),range(359))))
 np.save('lk.npy',d)
 c=np.load('coarse.npy')
 for i in list(range(0,328,15))+list(range(325,359)):print(i,'y',np.round(d[i,:,-1],1),'n',d[i,:,0],np.round(c[i,:2],1))

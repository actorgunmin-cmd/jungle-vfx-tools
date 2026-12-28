from measure import *
def fit(z):
 i=int(z[0,0]); j=int(z[0,1]); dt=j-i
 d=z[:,7]
 a=(z[:,2]-540.)/540.
 q=np.square(z[:,6])*np.minimum(z[:,8]/8,1)
 m=np.median(d)
 X=np.array([np.ones_like(a),a]).T
 v0=[m,0.]
 for n in range(6):
  e=d-X@v0
  wt=q/(1+(e/(1.15+.32*dt))**2)
  v0=np.linalg.solve((X.T*wt)@X+np.diag([0,2./dt]),(X.T*wt)@d)
 return [*v0,np.sum(wt),np.median(abs(d-X@v0)),np.median(z[:,5]),np.median(z[:,4])]
if __name__=='__main__':
 z=np.load('pairs1.npy')
 data=[]
 for i in range(359):
  t=z[z[:,0]==i]
  d=np.diff(cam[i:i+2,9])[0]
  a=fit(t) if len(t)>0 else [d,0,0,0,0,0]
  if len(t)<8 or abs(a[0]-d)>3 or (i%10==0) or 176<=i<199:print(i,len(t),[round(float(x),2) for x in a],round(d,1))
  data.append(a)
 data=np.array(data)
 print('int',np.round(np.cumsum(data[:,:2],0)[::10].T,1))
 np.save('coarse.npy',data)

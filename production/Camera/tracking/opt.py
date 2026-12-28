from rotation import project,split,center
import numpy as np,os
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.ndimage import gaussian_filter1d
pre=np.load('prelim.npy')
x=np.load('subpixel.npz')['pts']
c,p,f=split(pre)
x[np.linalg.norm(x-project(pre),axis=2)>17]=np.nan
P=p.copy()
ii,jj=np.where(np.isfinite(x[:,:,0]))
obs=x[ii,jj]
def init():
 return np.r_[np.column_stack([c,np.zeros(len(c))]).ravel(),p.ravel(),f]
def split4(k):
 return k[:1440].reshape(-1,4),k[1440:-1].reshape(-1,2),k[-1]
def project4(k):
 C,p,f=split4(k)
 rot=Rotation.from_rotvec(np.column_stack([-C[:,1],C[:,0],C[:,2]*5])/f)
 xp=np.column_stack((p-center,np.ones(len(p))*f))
 z=rot.as_matrix()@xp.T
 q=z[:,:2,:]*((f+C[:,3:4]*5)[:,:,None]/z[:,2:3,:])
 return q.transpose(0,2,1)+center
def residual(k):
 C,p,f=split4(k)
 z=project4(k)[ii,jj]
 return np.r_[(z-obs).ravel(),(np.diff(C,2,axis=0)*np.array([.35,.6,4.,5.])).ravel(),C[180]*50,C[:,2]*.12,C[:,3]*.2]
def jsparsity():
 ids=np.arange(1440).reshape(-1,4)
 mid=np.arange(1440,1440+len(P)*2).reshape(-1,2)
 fl=mid.max()+1
 poss=np.column_stack((ids[ii],mid[jj],np.full(len(ii),fl))).repeat(2,axis=0)
 acc=np.column_stack([ids[:-2].ravel(),ids[1:-1].ravel(),ids[2:].ravel()])
 args=[];n=0
 for a in (poss,acc,ids[180].reshape(-1,1),ids[:,2:3],ids[:,3:4]):
  args.append([np.repeat(np.arange(n,n+len(a)),a.shape[1]),a.ravel()]);n+=len(a)
 r,c=[np.concatenate(i) for i in zip(*args)]
 return coo_matrix((np.ones(len(r)),(r,c)),shape=(n,fl+1)).tocsr()
if __name__=='__main__':
 k=init()
 for it in range(3):
  sol=least_squares(residual,k,jac_sparsity=jsparsity(),x_scale='jac',max_nfev=80,loss='soft_l1',f_scale=[4.,1.5,.9][it],verbose=1)
  k=sol.x
  C,P,f=split4(k)
  errs=np.linalg.norm(project4(k)[ii,jj]-obs,axis=1)
  print('lens',f,'equiv',f*36/1920,'mags',np.percentile(errs,[25,50,75,95,99]),'maxroll',C[:,2].min(),C[:,2].max())
  print('eachpoint ms',np.round([np.median(errs[jj==j]) for j in range(20)],1))
  print('tens',np.round([np.median(errs[ii//20==j]) for j in range(18)],1))
  np.save("full.npy",k)
 print(np.round(C[::10],2))

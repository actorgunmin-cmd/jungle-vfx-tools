from assess import X,d,P,np,os
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.ndimage import gaussian_filter1d
os.environ['OPENBLAS_NUM_THREADS']='1'
ii,jj=np.where(np.isfinite(X[:,:,0]))
obs=X[ii,jj]
idx=np.arange(len(P))
center=np.array([959.5,539.5])
def init(d,P,fl=4400):
 return np.r_[np.column_stack([d,np.zeros(len(d))]).ravel(),P.ravel(),fl]
def split(k):
 return k[:1080].reshape(-1,3),k[1080:-1].reshape(-1,2),k[-1]
def project(k):
 c,p,f=split(k)
 rot=Rotation.from_rotvec(np.column_stack([-c[:,1],c[:,0],c[:,2]*5])/f)
 xp=np.column_stack((p-center,np.ones(len(p))*f))
 z=rot.as_matrix()@xp.T
 q=z[:,:2,:]*(f/z[:,2:3,:])
 return q.transpose(0,2,1)+center
def residual(k):
 c,p,f=split(k)
 z=project(k)[ii,jj]
 return np.r_[(z-obs).ravel(),(np.diff(c,2,axis=0)*np.array([.4,.6,2.0])).ravel(),c[180]*50,c[:,2]*.25]
def jsparsity():
 ids=np.arange(1080).reshape(-1,3)
 mid=np.arange(1080,1080+len(P)*2).reshape(-1,2)
 fl=mid.max()+1
 poss=np.column_stack((ids[ii],mid[jj],np.full(len(ii),fl))).repeat(2,axis=0)
 acc=np.column_stack([ids[:-2].ravel(),ids[1:-1].ravel(),ids[2:].ravel()])
 args=[];n=0
 for a in (poss,acc,ids[180].reshape(-1,1),ids[:,2:3]):
  args.append([np.repeat(np.arange(n,n+len(a)),a.shape[1]),a.ravel()]);n+=len(a)
 r,c=[np.concatenate(i) for i in zip(*args)]
 return coo_matrix((np.ones(len(r)),(r,c)),shape=(n,fl+1)).tocsr()
if __name__=='__main__':
 k=init(d,P)
 for it in range(3):
  sol=least_squares(residual,k,jac_sparsity=jsparsity(),x_scale='jac',max_nfev=80,loss='soft_l1',f_scale=[6.,2.,1.5][it],verbose=1)
  k=sol.x
  c,p,f=split(k)
  errs=np.linalg.norm(project(k)[ii,jj]-obs,axis=1)
  print('lens',f,'equiv',f*36/1920,'mags',np.percentile(errs,[25,50,75,95,99]),'maxroll',c[:,2].min(),c[:,2].max())
  print('eachpoint ms',np.round([np.median(errs[jj==j]) for j in idx],1))
  print('tens',np.round([np.median(errs[ii//20==j]) for j in range(18)],1))
  np.save("prelim.npy",k)

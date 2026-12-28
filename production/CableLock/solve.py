from measure import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
def solve(data):
 i,j=data[:,:2].astype(np.int32).T
 v,u,dy,dx,r,phase,amp=data[:,2:].T
 # Apparent axial displacement down rope. 2-D motion has aperture ambiguity, so
 # favor axial ridge position and down-weight tangential shift in low-detail patches.
 d=phase+.39*(dy-phase)
 dt=j-i
 weight=np.clip((r-.49)/.45,0,1)**2*np.clip(amp/7,.07,1)/np.sqrt(dt)
 v_ref=198.
 n=len(data)
 col=np.stack((2*i,2*i+1,2*j,2*j+1),axis=1)
 val=np.stack((np.ones(n),(v-540)/540,-np.ones(n),-(v+d-540)/540),axis=1)
 A=coo_matrix((val.ravel(),(np.repeat(np.arange(n),4),col.ravel())),shape=(n,720)).tocsr()
 slope=np.gradient(obs[:,0],axis=1)[:,390:650].mean(axis=1)
 base=np.median(obs[:,1,220:870],axis=1)
 qbase=540*1.022
 B=(1+slope**2)/base
 B=B*qbase/B[180]
 # Weak geometric scale prior prevents extrapolation from sparse one-sided arm holdouts.
 vv=np.zeros(720)
 vv[1::2]=B;vv[360]=(540-v_ref)*1.022
 strength=np.zeros(720);strength[1::2]=.0015;strength[360:362]=10000.
 w=weight
 for z in range(7):
  AA=A.T@diags(w)@A+diags(strength)
  x=spsolve(AA,strength*vv)
  err=A@x
  w=weight/(1+(err/(.77+.30*dt))**2)
 s=np.arange(360)
 # Fit measured lateral motion of the cylinder surface textures. Optical flow only
 # weakly separates the diagonal yarn movement from translation, so reduce its weight.
 At=coo_matrix((np.tile([-1.,1.],n),(np.repeat(np.arange(n),2),np.column_stack((i,j)).ravel())),shape=(n,360)).tocsr()
 dtheta=-dx/np.sqrt(np.maximum(145,(base[i]*.5)**2-u*u))
 wt=w/(1+((dy-phase)/1.3)**2)
 T=spsolve(At.T@diags(wt)@At+diags(np.ones(360)*.01),At.T@(wt*dtheta))
 T=T-T[180]
 q=x.reshape(360,2);q[:,1]/=540.
 cyl=540-q[:,0]/q[:,1]
 center_v=540+(222-q[:,0])/q[:,1]
 return np.column_stack((s,q,T,cyl,center_v))
if __name__=='__main__':
 z=solve(np.vstack([np.load('final1.npy'),np.load('pairs4.npy')]))
 np.savetxt('lock.csv',z,delimiter=',',header='i,q540,dqdy,twist_rad,clasp_y,creature_rest_y',comments='',fmt=['%i']+['%.7f']*5)
 print(np.round(z[::10],2))
 print(np.round(z[176:200],2))

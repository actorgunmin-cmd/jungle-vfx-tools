import csv
import opt
from opt import np,center,Rotation,split4,project4,gaussian_filter1d
k=np.load("full.npy")
old=(opt.ii.copy(),opt.jj.copy(),opt.obs.copy())
ii,jj,obs=old
val=[]
for s in range(5):
 omitted=(ii*7+jj*3)%5==s
 opt.ii,opt.jj,opt.obs=[t[~omitted] for t in old]
 sol=opt.least_squares(opt.residual,k,jac_sparsity=opt.jsparsity(),x_scale='jac',max_nfev=50,loss='soft_l1',f_scale=1.5,verbose=0)
 err=np.linalg.norm(project4(sol.x)[ii[omitted],jj[omitted]]-obs[omitted],axis=1)
 val.extend(err)
 print(s,'f',sol.x[-1],'holdout',np.percentile(err,[50,90,95]))
opt.ii,opt.jj,opt.obs=old
print('5 groups aggregate',np.percentile(val,[50,90,95]))
C,p,f=split4(k)
# low-pass the roll and tiny image scale changes, preserve the main camera movement
C[:,2:]=gaussian_filter1d(C[:,2:],1.75,axis=0,mode='nearest')
C[:,:2]=gaussian_filter1d(C[:,:2],.48,axis=0,mode='nearest')
C-=C[180].copy()
R=Rotation.from_rotvec(np.column_stack([-C[:,1],C[:,0],C[:,2]*5])/f).as_matrix()
fi=f+C[:,3]*5
K=np.repeat(np.eye(3)[None],360,axis=0)
K[:,0,0]=K[:,1,1]=fi
K[:,:2,2]=center
H=K@R@np.linalg.inv(K[180])
H/=H[:,2:3,2:3]
anchors=np.array([[0.,0,1],[1919.,0,1],[1919.,1079.,1],[0.,1079.,1],[*center,1]])
A=H@anchors.T
u=A[:,:2]/A[:,2:3]
B=np.linalg.inv(H)@anchors.T
v=B[:,:2]/B[:,2:3]
print('extent',np.min(v,axis=(0,2)),np.max(v,axis=(0,2)))
print('min and max reference point',u[:,:,4].min(0)-center,u[:,:,4].max(0)-center)
D=np.transpose(R,(0,2,1))[:,:,2]
Y,P=np.degrees(np.arctan2(D[:,:2],D[:,2:])).T
print('angle extents',Y.min(),Y.max(),P.min(),P.max())
# Relative local Blender rotation matrix. Blender local X right Y up Z backward vs CV X right Y down Z forward.
S=np.diag([1.,-1.,-1.])
rot=Rotation.from_matrix(S@np.transpose(R,(0,2,1))@S).as_quat()[:,[3,0,1,2]]
rot[rot[:,0]<0]*=-1
pred=project4(k)
errors=np.linalg.norm(pred[ii,jj]-obs,axis=1)
print('final residuals',len(errors),np.percentile(errors,[50,90,95]))
print('length',np.bincount(ii).min(),np.bincount(ii).max())
print('low',np.where((np.bincount(ii)<4)|(np.bincount(ii,weights=(errors<5))<3))[0])
with open('../camera_360.csv','w',encoding='utf-8',newline='') as out:
 w=csv.writer(out)
 w.writerow(['source_f0','blender_f1','sec','markers','under5px','median_residual_px','pan_right_deg','tilt_down_deg','ref_center_dx_px','ref_center_dy_px','fit_focal_px','lens_36mm','blender_local_qw','qx','qy','qz']+['H%d%d'%(a,b) for a in range(3) for b in range(3)])
 for i in range(360):
  e=errors[ii==i]
  w.writerow([i,i+1,round(i/24,6),len(e),np.sum(e<5),round(np.median(e),2),round(Y[i],5),round(P[i],5),*np.round(u[i,:,4]-center,3),round(fi[i],4),round(36*fi[i]/1920,6),*np.round(rot[i],10),*np.round(H[i].ravel(),13)])
with open('../wall_points.csv','w',encoding='utf-8',newline='') as out:
 w=csv.writer(out);w.writerow(['source_f0','marker','x_px','y_px','model_x_px','model_y_px','fit_residual_px'])
 for t,(i,j) in enumerate(zip(ii,jj)):w.writerow([i,j,*np.round(obs[t],3),*np.round(pred[i,j],3),round(errors[t],3)])
print('spot checks',[ (i,round(Y[i],2),round(P[i],2),np.round(u[i,:,4]-center,1).tolist(),len(errors[ii==i]),round(float(np.median(errors[ii==i])),2)) for i in (0,122,146,180,210,240,270,300,359)])

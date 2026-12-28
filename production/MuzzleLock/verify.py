from solve import *
import json
def independent(i):
 # Unused mid-shaft cross section at -116..-100. Reject cases where the optic mount
 # or lights obscure the back of the visible tube. Keep thresholds identical for both.
 a=cv.imread(str(base/f'{i}.png'),-1)[:,:,3].astype('f')/255
 X=np.arange(-116,-99)
 V=np.arange(-61,62,dtype=float)[:,None]
 t=a[51:174,184:201]
 y0=np.where(t>.5,V,90.).min(0)
 y1=np.where(t>.5,V,-90.).max(0)
 mid=(y0+y1)*.5
 known=(y0>-58)&(y1<58)&(abs(mid)<15)&(y1-y0>35)&(y1-y0<78)&(t[0]<.09)&(t[-1]<.09)
 if np.sum(known)<10 or np.std(mid[known])>1.9:return None
 return np.array([X[known],mid[known]])
def stats(a):
 if not len(a):return None
 x=np.array(a)
 return {'n':len(x),'median':round(float(np.median(x)),3),'p90':round(float(np.percentile(x,90)),3),'max':round(float(x.max()),3)}
if __name__=='__main__':
 new=np.loadtxt('track.csv',skiprows=1,delimiter=',')
 assert new.shape==(360,7) and np.array_equal(new[:,0],np.arange(360))
 assert np.isfinite(new).all()
 assert np.all((new[:,6]>=0)&(new[:,6]<=1))
 assert np.all((new[:,5]==((new[:,1]>=0)&(new[:,1]<1920)&(new[:,2]>=0)&(new[:,2]<1080))))
 assert np.max(abs(np.hypot(new[:,3],new[:,4])-1.))<1.e-6
 assert np.allclose(new,apply(),atol=.005)
 diff=new[:,1:3]-prev[:,1:3];distance=np.linalg.norm(diff,axis=1)
 angle=np.degrees(np.arctan2(prev[:,3]*new[:,4]-prev[:,4]*new[:,3],(prev[:,3:5]*new[:,3:5]).sum(1)))
 vv=new[:,5].astype(bool)
 vis=vv.nonzero()[0]; ab=[]; cd=[]; speed=[]; alpha=[]
 with open('audit.csv','w',newline='') as file:
  w=csv.writer(file);w.writerow('i old_visible new_visible change_x change_y delta_px signed_degrees confidence evidence pixels_per_frame prev_xsec_px new_xsec_px center_alpha'.split())
  for i,r in enumerate(new):
   e0=e1=al=''
   kind='absent' if i>=280 else 'outside'
   if i in manual:kind='hand_review'
   elif r[5]:
    kind='native_fit'
   sp=float(np.linalg.norm(new[i,1:3]-new[i-1,1:3])) if i else 0.
   if r[5]:
    hit=independent(i)
    im=full(i)
    al=int(im[int(round(r[2])),int(round(r[1])),3]);alpha.append(al)
    speed.append(sp)
    if hit is not None:
     U,V=hit; j,k=prev[i,3:5];a,b=r[3:5]
     posx=U*j-V*k-diff[i,0]
     posy=U*k+V*j-diff[i,1]
     e0=round(float(np.median(abs(V))),3)
     e1=round(float(np.median(abs(posy*a-posx*b))),3)
     ab.append(e0);cd.append(e1)
   w.writerow([i,int(prev[i,5]),int(r[5]),*np.round(diff[i],3),round(distance[i],3),round(angle[i],3),r[6],kind,round(sp,3),e0,e1,al])
 out=dict(start='f0 @ 24 fps',visible=int(vv.sum()),spans=np.where(np.diff(np.pad(vv.astype(int),1)))[0].reshape(-1,2).__sub__([0,1]).tolist(),changed_visibility=np.nonzero(prev[:,5]!=new[:,5])[0].tolist(),position_change_px=stats(distance[vv]),angle_change_abs_deg=stats(abs(angle[vv])),large_corrections=vis[distance[vv]>=5].tolist(),apparent_speed_px_per_frame=stats(speed),center_alpha_under_180=int(np.sum(np.array(alpha)<180)),held_out_axis_old=stats(ab),held_out_axis_new=stats(cd))
 print(json.dumps(out,indent=2))
 Path('metrics.json').write_text(json.dumps(out,indent=2))

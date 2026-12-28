from rotation import *
import cv2 as cv
cv.setNumThreads(2)
k=np.load('prelim.npy')
pred=project(k)
obs2=np.full_like(pred,np.nan)
quality=np.zeros(pred.shape[:2])
v=cv.VideoCapture("../../Rope_Action_1080p_15s.mp4")
for fr in range(360):
 ok,im=v.read()
 for j,(x,y) in enumerate(pred[fr]):
  a,b=round(x),round(y)
  if min(a,b,1919-a,1079-b)<11:continue
  radius=42
  x0,y0=max(0,a-radius),max(0,b-radius)
  patch=im[y0:b+radius+1,x0:a+radius+1,:]
  B,G,R=cv.split(patch.astype('float32'))
  if j in (0,1,2,16):
   s=B*.55+R*.45
   tmin=9
  elif j in (7,11):
   s=.3*B+.65*R-.25*G
   tmin=3.75
  elif j in (4,12):
   s=.25*B-G+.25*R
   tmin=6.5
  elif j==3:
   s=R+.45*B
   tmin=11
  else:
   s=R+.2*B-.4*G
   tmin=5.5
  s=cv.GaussianBlur(s,(15,15),3)-cv.GaussianBlur(s,(45,45),10)
  # refine using the local maximum with best confidence
  mask=cv.erode(((G>93)&(G-B>31)&(G-R>31)).astype('uint8'),np.ones((25,25),'uint8'))
  yy,xx=np.where((s>tmin)&(s==cv.dilate(s,np.ones((11,11),'uint8')))&(mask>0))
  if not len(yy):continue
  q=np.hypot(yy+y0-y,xx+x0-x)
  z=np.argmax(s[yy,xx]/(1+(q/22)**3))
  u,w=xx[z],yy[z]
  if q[z]>22 or min(u,w,s.shape[1]-1-u,s.shape[0]-1-w)<6:continue
  # subpixel center near local peak
  dd=np.arange(-6,7)
  weights=np.maximum(0,s[w-6:w+7,u-6:u+7]-.15*s[w,u])
  a,b=u+x0+(weights@dd).sum()/weights.sum(),w+y0+(dd@weights).sum()/weights.sum()
  obs2[fr,j]=a,b
  quality[fr,j]=s[w,u]
np.savez('subpixel.npz',pts=obs2,q=quality)
print('all',np.isfinite(obs2[:,:,0]).sum(0))
print('min',np.where(np.isfinite(obs2[:,:,0]).sum(1)<3)[0])
print('err',np.round(np.nanmedian(np.linalg.norm(obs2-pred,axis=2),axis=0),1))

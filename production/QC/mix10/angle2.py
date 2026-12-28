"""Jungle angle cut. Time is in original 24 fps film frames. Rebuild the POV foreground from its rendered QHD pass over the clean graded film. Do not flip hands or reverse time."""
import sys,os,csv,json,math,hashlib
from pathlib import Path
import cv2 as cv,numpy as np
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
R=Path('E:/GreenScreen_3D');os.chdir(R)
D=R/'QC/mix10';P=R/'AE/third';U=P/'uhd';A=R/'AE/early/axo5'
def table(size):
 r={}
 for name in ['Jungle_3P_v9_'+size+'_src.csv','Jungle_1P_v8_'+size+'_table.csv']:
  for v in csv.DictReader(open(U/name)):
   i=int(v['film_frame']);assert i not in r
   r[i]=v
 assert sorted(r)==list(range(360))
 return r
SOURCES={size:table(size) for size in ['2.5K','4K']}
def rd(p,h=None):
 b=p.read_bytes()
 if h:assert hashlib.sha1(b).hexdigest()==h,p
 f=cv.imdecode(np.frombuffer(b,'u1'),cv.IMREAD_UNCHANGED)
 assert f is not None,p
 return f
def u16(p):
 x=rd(p)
 assert x.dtype==np.uint16
 return x
def img(p):
 x=rd(p);return x if x.dtype==np.uint16 else x.astype('u2')*257
def sm(t):
 t=max(0,min(1,t));return t*t*(3-2*t)
# Sensor crop. Centre shifts in HD coordinates. Reversal without flipping: same firing hand, rope, optics and ballistic line.
a=PchipInterpolator([72,73,74,76,79,83],[[.171,-152,53],[.17,-142,66],[.163,-129,70],[.119,-77,48],[.039,-20,16],[0,0,0]],axis=0)
r=PchipInterpolator([89,92,95,97,98,99],[[0,0,0],[.023,-8,7],[.085,-27,27],[.127,-41,44],[.144,-39,41],[.152,-31,26]],axis=0)
b=PchipInterpolator([260,261,262,263,265,268,272],[[0,0,0],[.052,41,18],[.102,88,41],[.115,97,48],[.093,76,34],[.033,20,13],[0,0,0]],axis=0)
def cam(i):
 if 58<=i<72:
  u=sm((i-58)/13)
  return .121*u,105*u,-52*u
 if 72<=i<=83:return a(i)
 if 89<=i<=99:return r(i)
 if 100<=i<=111:
  t=1-sm((i-100)/11)
  return .108*t,69*t,-38*t
 if 260<=i<272:return b(i)
 if 278<=i<=287:
  # Measured last optical flow -29px/frame, next angle +19. Follow the look down and turn left at the end.
  f=(i-278)/9
  return .187*f**2.65,166*f**2.65,10*f**2.65
 if 288<=i<=299:
  u=1-sm((i-288)/11)
  return .135*u,68*u,-61*u
 return 0.,0.,0.
def mtx(i):
 t,dx,dy=cam(i)
 x=dx-t*960;y=dy-t*540
 assert -1920*t-1e-3<=x<=.001 and -1080*t-1e-3<=y<=.001,(i,t,x,y)
 return np.float32([[1+t,0,x],[0,1+t,y],[0,0,1]])
def reframe(im,mat,W,H,edge=cv.BORDER_REPLICATE):
 T=np.diag([W/1920,H/1080,1])@mat@np.diag([1920/im.shape[1],1080/im.shape[0],1])
 T[:2,2]+=(T[:2,:2].sum(1)-1)*.5
 if np.allclose(T,np.eye(3)) and im.shape[:2]==(H,W):return im
 return cv.warpAffine(im,T[:2],(W,H),flags=cv.INTER_CUBIC,borderMode=edge)
def shot(i):
 return ((72<=i<100) or (260<=i<288)) and i%5 in(0,2,3)
def kick(i):
 t=i-2.4;k=sum((1 if x%5==0 else .6)*min(1,(t-x+.25)/.55)*math.exp(-max(0,t-x-.3)/1.25) for x in range(72,100) if shot(x) and t>=x-.25)
 return 1.1*k*math.sin(t*1.3),-3.4*k
def plate(i):
 if 77<=i<=95:return u16(D/f'clean/{i:04d}.png')
 if i<100:return img(A/f'A11/A/{i:04d}.png')
 return img(A/f'B12/B/{i:04d}.png')
def creature(im,i,view,W,H):
 # Move the whole 3-D flight later in time. All poses are separate rendered exposures. The projected scale increases with proximity to the left shoulder.
 j=i-6
 q=u16(A/f'pass_t10/rgba/{j:04d}.png')
 u=max(0.,(j-83)/10)
 z=1+.61*u**2
 dx,dy=kick(i)
 # head stays clear of the rifle during its rise. As it approaches the near shoulder the tail follows across frame.
 anchor= max(300,1370-116*(j-83))
 M=np.float32([[z,0,(1-z)*anchor-220*u**2.9+dx],[0,z,(1-z)*1080+dy],[0,0,1]])
 # Padding at the bottom remains outside the frame whenever the rendered character clips the gate.
 q=reframe(q,view@M,W,H,cv.BORDER_CONSTANT)
 x,y,w,h=cv.boundingRect((q[:,:,3]>0).astype("u1"))
 if w==0: return im
 X=max(0,x-W//17);Y=max(0,y-H//18);r=np.s_[Y:min(y+h+H//9,H),X:min(x+w+W//18,W)]
 fg=q[r].astype('f')/65535
 alpha=fg[...,3]
 gun=u16(A/f'layers_A11/A/hands_gun/72/{i:04d}.png')[...,3]
 g=reframe(gun,view,W,H)[r].astype('f')/65535
 def shade(dx,dy,s):
  a=cv.resize(alpha,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
  t=W/1920/4
  a=cv.GaussianBlur(a,(0,0),s*t)
  a=cv.warpAffine(a,np.float32([[1,0,dx*t],[0,1,dy*t]]),(a.shape[1],a.shape[0]),borderMode=cv.BORDER_REPLICATE)
  return cv.resize(a,(alpha.shape[1],alpha.shape[0]))*g
 v=1-.74*sm((j-87)/5)
 shadow=(.28*shade(-6,13,9)+.22*shade(-18,32,27))*v
 b0=im[r].astype('f')/65535
 c=b0*(1-shadow[...,None]*np.float32([.86,.78,1]))
 rgb=np.minimum(fg[:,:,:3],alpha[...,None])
 a=(1-alpha[...,None])*c+rgb
 im[r]=np.rint(a.clip(0,1)*65535).astype('u2')
 return im
# Response to the same pink discharge on both sides of a cut. Distances in image space; no centre-screen wash.
fire={69:(246,1020,.016),70:(246,1032,.087),71:(222,1016,.25),72:(856,744,.265),73:(834,766,.105),74:(798,768,.021),98:(910,506,.033),99:(875,568,.073),100:(120,1002,.084),101:(68,974,.05),102:(52,926,.014)}
def glint(im,i,view,W,H):
 if i not in fire:return im
 cx,cy,gain=fire[i];cx,cy=(view@[cx,cy,1])[:2]
 x,y=round(cx*W/1920),round(cy*H/1080);f=W/1920
 xb,xe=max(0,x-round(730*f)),min(W,x+round(730*f));yb,ye=max(0,y-round(380*f)),min(H,y+round(380*f))
 yy,xx=np.ogrid[yb:ye,xb:xe];yy=((yy-y)/f).astype('f');xx=((xx-x)/f).astype('f')
 d=xx*xx+yy*yy
 q=gain*(.62*np.exp(-d/34000)+.74*np.exp(-d/3900)+.34*np.exp(-xx**2/109000-(yy+.035*xx)**2/130.))
 u=im[yb:ye,xb:xe].astype('f')
 im[yb:ye,xb:xe]=np.rint(u+(65535-u)*q[...,None]*np.float32([.69,.23,1])).astype('u2')
 return im
def render(i,W):
 H=W*9//16;M=mtx(i)
 if 72<=i<100 or 260<=i<288:f=plate(i)
 else:
  row=SOURCES['4K' if W>2560 else '2.5K'][i];f=rd(P/row['path'],row['sha1'])
  assert f.dtype==np.uint16
 if W<1500:f=cv.resize(f,(W,H),interpolation=cv.INTER_AREA)
 im=reframe(f,M,W,H)
 if 83<=i<=99:im=creature(im,i,M,W,H)
 return glint(im,i,M,W,H)
edited=[n for n in range(360) if cam(n)[0]>0 or 77<=n<=99]
def batch(i,tag,W):
 d=D/tag;d.mkdir(exist_ok=True);p=d/f'{i:04d}.png'
 assert not p.exists(),p
 im=render(i,W)
 if W<1500:im=np.rint(im/257).astype('u1')
 assert cv.imwrite(str(p),im,[cv.IMWRITE_PNG_COMPRESSION,0])
 return i
if __name__=='__main__':
 mode=sys.argv[1];w=int(sys.argv[2])
 with ThreadPoolExecutor(4) as pool:
  for i in pool.map(lambda i:batch(i,mode,w),edited):
   if i%8==0:print(mode,i,flush=True)
 print('Done',mode,len(edited))
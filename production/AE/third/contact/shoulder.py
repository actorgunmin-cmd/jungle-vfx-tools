"""sitting on the hood, f100-129 (new axolotl of Leap/v4c only): tight shade under feet, seat and root of the tail, and the real fur of the hood a few pixels over the lower edge.
The fur is the film itself: the axolotl layer is opened in strands there, so the hood below shows"""
import sys;sys.path.insert(0,'contact');import final_contact as F,numpy as np,cv2
G,sm=F.G,F.sm;RN=np.random.default_rng(7);N1=cv2.GaussianBlur(RN.random((1,4096)).astype('f4'),(0,0),2.6);N1=((N1-N1.mean())/N1.std())[0];N2=cv2.GaussianBlur(RN.random((1,4096)).astype('f4'),(0,0),7.);N2=((N2-N2.mean())/N2.std())[0]
def shoulder(i,X,B):
    p=F.pts(i);L=[p[k] for k in('legN','legF') if k in p]
    if not L:return None
    w=min(q[3] for q in L);xs=[q[0] for q in L];ys=[q[1] for q in L];cx,cy=float(np.mean(xs)),float(np.mean(ys));X0,X1=int(max(0,cx-190)),int(min(1920,cx+190));Y0,Y1=int(cy-120),int(cy+130);a=X[Y0:Y1,X0:X1,3];b=B[Y0:Y1,X0:X1];h,v=a.shape;yy,xx=np.mgrid[Y0:Y1,X0:X1].astype('f4')
    r=sm((yy-(min(ys)-42))/30)*sm((150-np.abs(xx-cx))/45)*w                                       # what sits: below the hips
    s=lambda dx,dy:cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(v,h),borderMode=cv2.BORDER_REPLICATE)
    k=1-(1-.50*sm(G(a,1.6)*1.7))*(1-.66*sm(G(s(1,5),3.)*1.4))*(1-.55*np.clip(G(s(2,12),10.)*1.25,0,1));solid=a>.5;up_=np.maximum.accumulate(solid,0);dn=np.maximum.accumulate(solid[::-1],0)[::-1];open_=G((~(dn&~solid)).astype('f4'),2.)          # 0 in gaps between the legs and above the tail: there only a hint of shade
    A=np.clip(k*r*(.30+.70*sm(open_*1.3-.2)),0,.88)*b*.77
    # height of the fur over the lower edge
    d=np.full((h,v),99.,'f4');run=np.full(v,99.,'f4');seen=np.zeros(v,bool)
    for y in range(h-1,-1,-1):end=(run<99)&~solid[y]&seen;seen|=solid[y];blk=end if y==h-1 else (blk|end);run=np.where(solid[y]&~blk,np.minimum(run+1,99) if y<h-1 else 1,np.where(blk,99,0));d[y]=run                # pixels down to the edge below
    gy=cv2.Sobel(G(a,4.),cv2.CV_32F,0,1);gx=cv2.Sobel(G(a,4.),cv2.CV_32F,1,0);face=sm((-gy/np.maximum(np.hypot(gx,gy),1e-5)-.55)/.35);u=(xx-cx)+.30*(yy-cy);n1=np.interp(u.ravel()*1.+2048,np.arange(4096),N1).reshape(h,v);n2=np.interp(u.ravel()+2048,np.arange(4096),N2).reshape(h,v)
    near=np.zeros((h,v),'f4')
    for q in L:near=np.maximum(near,sm(1.6-np.hypot(xx-q[0],yy-q[1]-8)/24.))
    hh=np.clip(2.6+.7*n1+1.1*n2,0,7)*(1-.5*near)
    y2=np.clip((yy-Y0+d+4).astype(int),0,h-1);below=b[y2,(xx-X0).astype(int)]                       # only where the hood is really under that edge
    d=np.where(d<40,cv2.GaussianBlur(np.minimum(d,40),(0,0),sigmaX=1.8,sigmaY=.01),d);c=sm((hh-d)/3.6+.5)*(d<30)*sm((below-.6)/.3)*r*b;c=G(c,1.0)*.72*G(face,1.5)*sm(a/.12)
    A=A*(1-.55*c)                                                                                 # strands in front catch light again
    low=np.clip((G(a,3.)-G(s(-1,-5),3.))*3,0,1);t=np.clip(.40*r*b*sm((G(b,3.)-.35)/.5)*low,0,.5)*sm(a)*(1-c);X2=X.copy();X2[Y0:Y1,X0:X1]*=(1-c)[...,None]
    return (X0,Y0,X1,Y1),A,t,X2

"""CPU pinhole rasterizer for curved, torn, ribbed leaf meshes & subpixel particles."""
from scene import *
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import csv,time,sys
f32=np.float32
def rot(ax,ay,az):
    a,b,c=np.cos([ax,ay,az]);d,e,f=np.sin([ax,ay,az])
    return np.array(((b*c,d*e*c-a*f,a*e*c+d*f),(b*f,d*e*f+a*c,a*e*f-d*c),(-e,d*b,a*b)),f32)
@lru_cache(None)
def mesh(seed,torn):
    # Grid along midrib. Notches change actual outer vertices, not an opacity decal.
    rng=np.random.default_rng(seed+1088)
    nu,nv=(13,5) if torn else (33,9)
    u,v=np.meshgrid(np.linspace(0,1,nu,dtype=f32),np.linspace(-1,1,nv,dtype=f32),indexing='ij')
    p=rng.uniform(0,6.28)
    o=rng.uniform(-.16,.18)
    asym=rng.uniform(-.15,.19)
    notch=rng.uniform(.92,1.,(nu,2)).astype(f32)
    for _ in range(2 if torn else rng.integers(0,4)):
        k=rng.integers(2,nu-2);j=rng.integers(0,2)
        notch[k,j]*=rng.uniform(.46,.76)
    shape=rng.uniform(.13,.235) if not torn else rng.uniform(.18,.38)
    if torn:
        u=u*(.73+.18*np.sin(v*4+p))+.1
        u[0]+=rng.uniform(.0,.19,size=nv)
    width=np.power(np.maximum(0.,np.sin(u*np.pi)),.72)*shape*(.82+u*.31)
    y=width*v*(1+np.where(v<0,notch[:,0,None]-1.,notch[:,1,None]-1.)*np.abs(v)**3)
    x=u-.5+asym*(v**2)*width
    # Rotate the local cross-section and bend the apex; individual ribs are raised.
    rib=np.exp(-np.square(v/.097))
    z=.39*abs(y)+.009*rib+.019*np.sin(14*u+p)*v**2+.012*np.sin(15*np.pi*u-3*abs(v))*abs(v)
    theta=(u-.5)*rng.uniform(.4,1.98)
    zz=np.sin(theta)*y+np.cos(theta)*z+o*4*(u-.43)**2+.043*np.sin(4.4*u+p)
    yy=np.cos(theta)*y-np.sin(theta)*z+asym*u**2
    verts=np.stack((x,yy,zz),axis=2).astype(f32)
    norm=unit(np.cross(np.gradient(verts,axis=0),np.gradient(verts,axis=1)))
    start=np.arange(nu*nv).reshape(nu,nv)[:-1,:-1].reshape(-1)
    faces=np.concatenate([start[:,None]+[0,1,nv],start[:,None]+[1,nv+1,nv]])
    return verts.reshape(-1,3),norm.reshape(-1,3),np.column_stack((u.ravel(),v.ravel())),faces
def leaf_patch(i,index,pt,center,radius,t,near=False):
    b0,life,_,_,_,_,_,_,_,_,length,_,ph,spin,typ,*_=data[index]
    torn=typ==1
    verts,norm,uv,faces=mesh(index%83,torn)
    # Euler flutter is coupled to the decaying angular speed and time in flight.
    R=rot(1.9*math.sin(4.2*t+ph)+.64*spin*t,.86*math.sin(7.1*t+ph)+spin*t*.34,ph*2+spin*(.41*t+.15*(1.-math.exp(-3.1*t))))
    # Elastic lamina flutters: bend and twist the actual vertices; adjust normals by the inverse Jacobian.
    bend=.167*math.sin(t*14.1+ph)*math.exp(-.87*t)
    twist=.18*math.cos(t*12.3+ph)*math.exp(-.81*t)
    bent=verts.copy()
    xx,yy=verts[:,0],verts[:,1]
    bent[:,2]+=bend*xx**2+twist*xx*yy
    nn=norm.copy()
    nn[:,0]-=(2.*bend*xx+twist*yy)*norm[:,2]
    nn[:,1]-=twist*xx*norm[:,2]
    P=bent@R.T*f32(length)+pt.astype(f32)
    normal=nn@R.T
    q=np.stack((F*P[:,0]+960*P[:,2],F*P[:,1]+540*P[:,2],P[:,2]),axis=1)@M[i].astype(f32).T
    pix=q[:,:2]/q[:,2,None]
    fac=2 if radius<45 else 1
    origin=np.floor(pix.min(axis=0)).astype(int)-2
    pix=(pix-origin.astype(f32))*fac
    w,h=np.ceil(pix.max(axis=0)/fac).astype(int)+2
    if w*h>400000:return None
    tri=pix[faces]
    base=tri.min(axis=1).astype(np.int32)
    dim=np.ceil(tri.max(axis=1)).astype(np.int32)-base
    counts=dim[:,0]*dim[:,1]
    ii=np.repeat(np.arange(len(faces),dtype=np.int32),counts)
    if len(ii)==0:return None
    j=np.arange(len(ii),dtype=np.int32)-np.repeat(np.cumsum(counts,dtype=np.int32)-counts,counts)
    X=base[ii,0]+j%dim[ii,0];Y=base[ii,1]+j//dim[ii,0]
    a=tri[:,0]; b=tri[:,1]-a; c=tri[:,2]-a
    dx=X.astype(f32)+.5-a[ii,0];dy=Y.astype(f32)+.5-a[ii,1]
    det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>.00001)
    k=(dx*c[ii,1]-dy*c[ii,0])*inv[ii]
    l=(dy*b[ii,0]-dx*b[ii,1])*inv[ii]
    valid=(k>=0)&(l>=0)&(k+l<=1)&(inv[ii]!=0)&(X>=0)&(X<w*fac)&(Y>=0)&(Y<h*fac)
    if not valid.any():return None
    idx=Y[valid]*w*fac+X[valid]
    fid=faces[ii[valid]]
    coeff=np.stack((1-k[valid]-l[valid],k[valid],l[valid]),1)/q[fid,2]
    z=1./coeff.sum(1);coeff*=z[:,None]
    # Resolve self-occlusion on curling edges.
    buf=np.full(w*h*fac**2,np.inf,f32)
    np.minimum.at(buf,idx,z)
    vis=z<=buf[idx]
    idx=idx[vis];fid=fid[vis];coeff=coeff[vis]
    n=unit(np.einsum('ij,ijk->ik',coeff,normal[fid]))
    uvp=np.einsum('ij,ijk->ik',coeff,uv[fid])
    u,v=uvp.T
    eye=unit(-pt.astype(f32))
    n*=np.where((n@eye)<0,-1.,1.).astype(f32)[:,None]
    # Rib masks, serrated veinlets and stochastic leaf-surface variation.
    vein=np.exp(-(np.sin(np.pi*(u*10.-np.abs(v)*.96+.08*np.sin(v*6)))*7.)**2)
    rib=np.exp(-np.square(v/.061))
    border=np.exp(-np.square((np.abs(v)-.97)/.063))
    bumps=.5+.5*np.sin(u*59+ph)*np.sin(v*17+12*u+ph)
    pigment=.81+.20*bumps+.18*vein+.36*rib+.24*border
    key=unit(np.array([.53,-.85,-.34],f32))
    moon=np.abs(n@key)
    view=np.clip(n@eye,0,1)
    fres=(1.-view)**3
    spec=np.maximum(0,n@unit(key+eye))**29
    spec2=np.maximum(0,n@unit(np.array([-.65,-.47,-.26],f32)+eye))**52
    sky=np.clip(.41+.53*moon+.17*fres-.18*n[:,1],.08,1.4)
    glint=(spec*.82+spec2*.51)*(.55+.54*bumps+.11*vein)
    variation=.5+.5*math.cos(ph*2.2)
    basecolor=np.array([46+36*variation,82+53*variation,14+34*variation],f32)
    if index%13==8:basecolor=np.array([22,69,81],f32)
    rgb=sky[:,None]*pigment[:,None]*basecolor
    rgb+=(vein*.25+rib*.40+border*.49)[:,None]*np.array([53,45,34],f32)
    rgb+=(.28+.72*moon)[:,None]*(np.exp(-((u-.72)*9)**2)*np.exp(-((np.abs(v)-.65)*5)**2))[:,None]*np.array([48,32,2],f32)
    rgb+=glint[:,None]*np.array([166,141,78],f32)+(fres*moon)[:,None]*np.array([51,38,15],f32)
    # Wet surface reflects actual tracked rose source and the short, hot collar of each impact.
    mx,my,ddx,ddy,vis0,conf=MUZ[i]
    x,y=center
    near_muz=math.exp(-((x-mx)**2+(y-my)**2)/97000)*(.76+.24*math.cos(i*1.256637)) if conf>0 else 0.
    pink=.88*near_muz+.48*math.exp(-t*6.5)
    if pink>.008:
        pl=unit(np.array([np.clip((mx-x)/410,-1.,1.),np.clip((my-y)/410,-1.,1.),-.48],f32))
        reflected=np.maximum(0,n@unit(pl+eye))**12
        rgb+=pink*(.23+.62*np.abs(n@pl)+reflected)[:,None]*np.array([86,12,139],f32)
    out=np.zeros((w*h*fac**2,4),f32)
    out[idx,:3]=np.clip(rgb,0,255)
    out[idx,3]=255
    out=out.reshape(h*fac,w*fac,4)
    if fac>1:out=cv.resize(out,(w,h),interpolation=cv.INTER_AREA)
    return out,origin
def blur_patch(patch,corner,vel,z):
    a,b=vel*.155
    dof=max(.66,min(15.,abs(1/z-1/2.3)*5.8))
    h,w=patch.shape[:2];p=int(math.ceil(2.75*dof))
    l=p+int(abs(a)*.55); t=p+int(abs(b)*.55)
    # Gaussian thin-lens footprint; linear shutter integration across exposure.
    buf=np.zeros((h+t*2,w+l*2,4),f32)
    if dof>3:
        p0=cv.copyMakeBorder(patch,p,p,p,p,cv.BORDER_CONSTANT)
        fac=max(2,round(dof/1.9));oh,ow=p0.shape[:2]
        low=cv.resize(p0,(max(1,ow//fac),max(1,oh//fac)),interpolation=cv.INTER_AREA)
        patch=cv.resize(cv.GaussianBlur(low,(0,0),dof/fac),(ow,oh))
        corner=corner-p
        h,w=patch.shape[:2]
        l=l-p+2;t=t-p+2
        buf=np.zeros((h+t*2,w+l*2,4),f32)
    n=max(1,min(24,int(math.hypot(a,b)/max(1.1,dof))+1))
    for s in (np.arange(n)+.5)/n-.5:
        x=round(l+a*s); y=round(t+b*s)
        buf[y:y+h,x:x+w]+=patch
    buf*=1/n
    if dof<=3.:buf=cv.GaussianBlur(buf,(0,0),dof)
    return buf,corner-[l,t]
def over(canvas,patch,origin,alpha):
    x,y=origin;h,w=patch.shape[:2]
    x0=max(x,0);x1=min(x+w,W);y0=max(y,0);y1=min(y+h,H)
    if x1<=x0 or y1<=y0:return
    src=patch[y0-y:y1-y,x0-x:x1-x]*alpha
    q=canvas[y0:y1,x0:x1]
    q*=1.-src[:,:,3:4]*(1./255.)
    q+=src
def particle(canvas,k,xy,z,size,vel,alpha,age,i):
    typ=data[k,14];phase=data[k,12]
    x,y=xy
    dx,dy=vel*(.14 if typ==3 else .17)
    length=math.hypot(dx,dy)
    sigma=math.sqrt(max(.65,size*.55)**2+(.48+abs(1/z-1/2.3)*3.9)**2)
    strength=alpha*min(1.,(size+.58)**2/sigma**2)*min(1.,(6.6*sigma)/max(.01,length))
    if typ==3: strength*=.48+.52*math.cos(phase+age*13.)**4
    if strength<.006:return
    x1=max(0,math.floor(x-abs(dx)*.5-3*sigma));x2=min(W,math.ceil(x+abs(dx)*.5+3*sigma+1))
    y1=max(0,math.floor(y-abs(dy)*.5-3*sigma));y2=min(H,math.ceil(y+abs(dy)*.5+3*sigma+1))
    if x1>=x2 or y1>=y2:return
    xx=np.arange(x1,x2,dtype=f32)[None,:]-float(x)
    yy=np.arange(y1,y2,dtype=f32)[:,None]-float(y)
    along=np.clip((xx*float(dx)+yy*float(dy))/(length**2+.01),-.5,.5)
    d2=(xx-along*float(dx))**2+(yy-along*float(dy))**2
    a=np.exp(-.5*d2/float(sigma*sigma))*float(strength)
    tint=math.exp(-age*5.6)
    if typ==3:color=[227+27*tint,202-61*tint,147+108*tint]
    elif typ==2:color=[157+78*tint,182-66*tint,101+148*tint]
    else:color=[89+71*tint,165-79*tint,134+68*tint]
    q=canvas[y1:y2,x1:x2]
    q*=(1-a[:,:,None])
    q+=a[:,:,None]*np.array(color+[255],f32)

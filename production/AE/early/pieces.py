"""the coloured flakes a raider breaks into: own light per wing, smear along their travel, a little bleed (they came out as flat paper)"""
import numpy as np,torch,cv2
from scipy import ndimage as N
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def mask(c):
    m=np.minimum(c[0],c[1]);yel=sm((m-2.0*c[2])/(m+.004)*2.2)*sm((m-.05)/.06)*sm((c[1]/(c[0]+.004)-.44)/.10);grn=sm((c[1]-1.5*np.maximum(c[0],c[2]))/(c[1]+.004)*3)*sm((c[1]-.05)/.06);return np.maximum(yel,grn)
def lum8(c):return np.uint8(np.clip(c[:3].max(0)/(c[:3].max(0)+.35),0,1)*255)
def shade(q,raw,prev,nxt):
    """q premultiplied graded layer, raw = same frame before grading, prev/nxt neighbours before grading"""
    dev=q.device;Q=q.cpu().numpy().astype('f4');r=raw.cpu().numpy().astype('f4');m=mask(r)
    l,n=N.label(N.binary_opening(m>.4))
    if not n:return q,None
    A,B=lum8(prev.cpu().numpy()),lum8(nxt.cpu().numpy());fl=cv2.calcOpticalFlowFarneback(A,B,None,.5,5,31,4,7,1.5,0)*.5
    sz=np.bincount(l.ravel(),minlength=n+1);idx=np.arange(1,n+1);H,W=l.shape;yy,xx=np.mgrid[:H,:W].astype('f4')
    cy,cx=N.mean(yy,l,idx),N.mean(xx,l,idx);sx=np.maximum(N.standard_deviation(xx,l,idx),1.);sy=np.maximum(N.standard_deviation(yy,l,idx),1.)
    g=np.random.default_rng(int(cx.sum())%9973);tone=np.r_[1,g.uniform(.42,1.12,n)].astype('f4');an=np.r_[0,g.uniform(-.9,.9,n)]
    # big clumps are many wings: cut their tone with a mottling instead of one value
    big=np.r_[False,sz[1:]>260];near=N.distance_transform_edt(l==0,return_distances=False,return_indices=True);L=l[near[0],near[1]];dist=np.hypot(near[0]-yy,near[1]-xx)
    mot=N.gaussian_filter(g.normal(size=(H,W)).astype('f4'),5.);mot=mot/mot.std()
    u=((xx-np.r_[0,cx][L])/np.r_[1,sx][L]*np.sin(an)[L]-(yy-np.r_[0,cy][L])/np.r_[1,sy][L]*np.cos(an)[L]).astype('f4')
    t=np.where(big[L],np.clip(.72+.27*mot,.3,1.2),tone[L]*(1+.30*np.tanh(u)))
    # veins and folds that the light compression flattened out
    y=r[:3].max(0);w=N.gaussian_filter(m,4.)+1e-3;loc=N.gaussian_filter(np.log(y+.03)*m,4.)/w;t=t*np.exp(np.clip((np.log(y+.03)-loc)*.55,-.22,.40))
    body=N.gaussian_filter((np.where(sz[l]>900,1,0)*(r[1]>1.35*r[0])).astype('f4'),3.);m=m*(1-sm(body*2.));m=np.clip(N.gaussian_filter(N.maximum_filter(m*(m>.25),7),1.6)*1.15,0,1);k=m[None]*1.;      # whole soft rim belongs to the flake, or it stays behind as an outline
    warm=np.stack([np.clip(.55+.5*t,0,1.1)**0,np.clip(t,.35,1.1)**.28,np.clip(t,.35,1.1)**.1]);own=np.clip(mask(r)*1.6,0,1);far=N.gaussian_filter(np.maximum(own,np.clip(own.max()*0+k[0]*0,0,1)),.8);t=1-(1-t)*np.where(t<1,np.clip(far*1.0+.0,0,1)**.5,1);F=Q.copy();F[:3]=Q[:3]*(1-k+k*t[None]*warm)
    # smear along each flake's travel
    mv=np.zeros((n+1,2),'f4')
    for a in(0,1):mv[1:,a]=N.median(fl[...,a],l,idx)
    s=np.hypot(*mv.T);ln=np.clip(s*.6,3.5,11.);dr=np.where(s[:,None]>.4,mv/np.maximum(s,1e-3)[:,None],np.array([[0.,1.]]));V=(dr*ln[:,None])[L].astype('f4')
    P=F*k;K=9;acc=0
    for j in range(K):
        a=(j/(K-1)-.5);acc=acc+np.stack([cv2.remap(c,xx-V[...,0]*a,yy-V[...,1]*a,cv2.INTER_LINEAR) for c in P])
    acc/=K;rest=F*(1-k);out=acc+rest*1.
    out[3]=np.maximum(Q[3]*(1-k[0]),0)+acc[3];hole=np.clip(Q[3]-out[3],0,1)*sm((14-dist)/14);solid=N.gaussian_filter(Q[3],5.);out[3]=np.clip(out[3]+hole*sm((solid-.75)/.2),0,1)   # inside the body a flake never opens a hole
    glow=np.stack([N.gaussian_filter(c,5.) for c in acc[:3]])*.30+np.stack([N.gaussian_filter(c,16.) for c in acc[:3]])*.30
    return torch.from_numpy(out.astype('f4')).to(dev),torch.from_numpy(glow.astype('f4')).to(dev)

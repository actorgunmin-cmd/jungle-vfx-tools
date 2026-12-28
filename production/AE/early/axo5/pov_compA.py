"""First-person compositor, scene linear.  pov_comp.py <A|B> <frames|all> [outdir]
Still depth plates are re-projected with the exact camera and integrated over the real shutter; the forest moves on top:
bending plants, three drifting fog slabs, running falls, breathing blooms, swarm, spores, light of each shot."""
import sys,os,math,numpy as np,cv2 as cv,torch,torch.nn.functional as TF
from pathlib import Path
E=Path('E:/GreenScreen_3D/AE/early');sys.path.insert(0,str(E));import povcommon as pc
P=E/'plates';R3=E.parents[1];dev=os.environ.get('DEV','cuda');W,H=1920,1080;F=pc.F;torch.set_grad_enabled(False)
shot=sys.argv[1];a0,a1=(72,100) if shot=='A' else (260,288);YAW=math.radians(14.5 if shot=='A' else -22.);REF=(78,92) if shot=='A' else (266,280)
ids=range(a0,a1) if sys.argv[2]=='all' else [int(x) for x in sys.argv[2].split(',')];OUT=E/(sys.argv[3] if len(sys.argv)>3 else 'pov')/shot
T=lambda x,h=False:torch.as_tensor(np.asarray(x),device=dev,dtype=torch.float16 if h else torch.float32)
sm=lambda x:(lambda t:t*t*(3-2*t))(x.clamp(0,1))
def gauss(x,s):
    if s<.3:return x
    k=max(1,int(s/3.));y=TF.interpolate(x,scale_factor=1/k,mode='area') if k>1 else x
    q=s/k;n=int(3*q+1);g=torch.exp(-.5*(torch.arange(-n,n+1,device=dev,dtype=x.dtype)/q)**2);g/=g.sum();c=y.shape[1]
    y=TF.conv2d(TF.pad(y,(n,n,0,0),mode='replicate'),g.view(1,1,1,-1).expand(c,1,1,-1),groups=c);y=TF.conv2d(TF.pad(y,(0,0,n,n),mode='replicate'),g.view(1,1,-1,1).expand(c,1,-1,1),groups=c)
    return TF.interpolate(y,size=x.shape[-2:],mode='bilinear',align_corners=False) if k>1 else y
def disc(x,d):
    n=int(math.ceil(d/2));
    if n<1:return x
    y,z=torch.meshgrid(*[torch.arange(-n,n+1,device=dev,dtype=x.dtype)]*2,indexing='ij');k=(d/2+.5-torch.sqrt(y*y+z*z)).clamp(0,1);k/=k.sum();c=x.shape[1]
    return TF.conv2d(TF.pad(x,(n,)*4,mode='replicate'),k.view(1,1,*k.shape).expand(c,1,-1,-1),groups=c)
def fill(z,a):
    """push-pull depth fill"""
    lv=[(z*a,a)]
    while min(lv[-1][0].shape[-2:])>4:
        u,v=lv[-1];lv.append((TF.avg_pool2d(u,2,ceil_mode=True),TF.avg_pool2d(v,2,ceil_mode=True)))
    y=lv[-1][0]/lv[-1][1].clamp(min=1e-6)
    for u,v in lv[-2::-1]:y=TF.interpolate(y,size=u.shape[-2:],mode='bilinear',align_corners=False);w=(v*4).clamp(0,1);y=y*(1-w)+w*u/v.clamp(min=1e-6)
    return y
def noise(h,w,cells,seed):
    g=torch.Generator().manual_seed(seed);x=torch.zeros(1,1,h,w,device=dev);am=1.
    for o in range(3):
        n=torch.rand(1,1,max(2,int(cells*h/w*2**o))+1,int(cells*2**o)+1,generator=g).to(dev);x+=am*(TF.interpolate(n,size=(h,w),mode='bicubic',align_corners=True)-.5);am*=.5
    return x
def calm(q):
    """the matte of shutter-blurred parts keeps a sampling dither; smooth it only there, solid parts stay sharp"""
    a=q[3:].clamp(0,1);w=sm(gauss((4*a*(1-a))[None],2.5)*1.9-.15)[0];return q*(1-w)+gauss(q[None],2.6)[0]*w
coc=lambda z:1.5+3.5*min(z,17.)/16.        # deep focus: a heavy blur behind the ship made it a miniature
GROOVE=float(os.environ.get('GROOVE','.0' if pc.rp.V2 else '.40'));FLR=float(os.environ.get('FLR','1.'))
class Plate:
    def __init__(s,layer,ref,lo=0,hi=1e9,blur=True):
        q=np.load(P/f'{shot}_{layer}_{ref:04d}.npz');c=T(np.nan_to_num(q['rgba'].astype('f4'))).permute(2,0,1)[None].clamp(0,30);z=T(q['z'].astype('f4'))[None,None];s.c=T(q['xyz']);s.b=q['border']
        a=c[:,3:];m=((z>=lo)&(z<hi)&(z<200)).float()*a;keep=m/a.clamp(min=1e-4);c=c*keep;zf=fill(z.clamp(max=60),(m>.5).float())
        if blur:                       # lens blur that grows with distance, baked once into the still plate
            out=0;tot=0;ed=[0,3.,5.,7.5,10.5,14.,99.];ed=[e for e in ed]
            for u,v in zip(ed[:-1],ed[1:]):
                k=((zf>=u)&(zf<v)).float()
                if k.mean()<1e-4:continue
                d=coc((u+min(v,17.))/2);kk=gauss(k,d/4);out=out+disc(c,d)*kk;tot=tot+kk
            c=out/tot.clamp(min=1e-3)
        s.t=c.half();s.z=gauss(zf,3.).half()
    def uv(s,X):
        d=X-s.c;r=d.norm(dim=-1);x=d[...,0]*math.cos(YAW)-d[...,1]*math.sin(YAW);y=d[...,0]*math.sin(YAW)+d[...,1]*math.cos(YAW)
        lon=torch.atan2(x,y);lat=torch.asin((d[...,2]/r).clamp(-1,1));u=(lon/math.pi*180+70)/140;v=(lat/math.pi*180+50)/90;b=s.b
        return torch.stack([(u-b[0])/(b[1]-b[0])*2-1,1-(v-b[2])/(b[3]-b[2])*2],-1),r
    def hit(s,o,D,n=6):
        e=o-s.c;b=(D*e).sum(-1);k=(e*e).sum();r=TF.grid_sample(s.z.float(),s.uv(o+D*8.)[0][None],padding_mode='border',align_corners=False)[0,0]
        for _ in range(n):
            t=-b+torch.sqrt((b*b-k+r*r).clamp(min=1e-3));t=t.clamp(min=.3);X=o+D*t[...,None];g,_=s.uv(X);r=.35*r+.65*TF.grid_sample(s.z.float(),g[None],padding_mode='border',align_corners=False)[0,0]
        return X,g,t
def rays(R,o,sub=2):
    y,x=torch.meshgrid((torch.arange(H//sub,device=dev)+.5)*sub,(torch.arange(W//sub,device=dev)+.5)*sub,indexing='ij')
    D=torch.stack([(x-W/2)/F,-(y-H/2)/F,-torch.ones_like(x)],-1);D=D/D.norm(dim=-1,keepdim=True);return D@T(R).T
def pose(t):
    i=int(math.floor(t));i=min(max(i,a0),a1-2);f=t-i;A,B=pc.CAM[i],pc.CAM[i+1];R=(1-f)*A[:3,:3]+f*B[:3,:3];U,_,V=np.linalg.svd(R);return U@V,(1-f)*A[:3,3]+f*B[:3,3]
MIDL=float(os.environ.get('MIDL','7.5'))
def normal(X,s):
    p=gauss(X.permute(2,0,1)[None],s);dx=TF.pad(p[...,2:]-p[...,:-2],(1,1,0,0),mode='replicate');dy=TF.pad(p[...,2:,:]-p[...,:-2,:],(0,0,1,1),mode='replicate');n=torch.cross(dy[0],dx[0],dim=0).permute(1,2,0);return n/n.norm(dim=-1,keepdim=True).clamp(min=1e-9)
def facing(N,L,w):L=L/L.norm(dim=-1,keepdim=True).clamp(min=1e-6);return ((N*L).sum(-1,keepdim=True).add(w)/(1+w)).clamp(min=0)
up=lambda x:TF.interpolate(x,size=(H,W),mode='bilinear',align_corners=False)
shots=[b for b in range(a0,a1) if pc.fired(b)];MZ={}
for b in range(a0,a1):R,o=pc.CAM[b][:3,:3],pc.CAM[b][:3,3];m,g,_,_=pc.pose(b);MZ[b]=(R@m+o,R@(-g[:,2]))
life=dict(np.load(E/(f'life_{shot}_v3p5.npz')));NM=int(life['nmain']);TR={int(q[0]):q[1:] for q in life['track']}
GDK={260:64.,261:36.,262:16.};GD=lambda t:float(np.interp(t,range(a0-1,a1+1),[GDK.get(j,0.) if a0<=j<a1 else 2*GDK.get(min(max(j,a0),a1-1),0.)-GDK.get(a0+1 if j<a0 else a1-2,0.) for j in range(a0-1,a1+1)]))
MZ0=dict(MZ);TR0={b:q.copy() for b,q in TR.items()}
assert pc.MATCH;pc.MATCH=False;MZo={}
for b in range(a0,a1):R,o=pc.CAM[b][:3,:3],pc.CAM[b][:3,3];m,g,_,_=pc.pose(b);MZo[b]=R@m+o
pc.MATCH=True
def goff(b):return MZ[b][0]-MZo[b]          # the bore of the hip hold against the one the hearts were rendered from
def SH(b):return b in MZ and np.linalg.norm(goff(b))>1e-4
for b,q in TR.items():
    if SH(b):l_=float(q[11]) if len(q)>11 and q[11]>0 else 14.;t_=q[:3]+q[3:6]*l_;q[:3]=q[:3]+goff(b);d_=t_-q[:3];q[3:6]=d_/np.linalg.norm(d_)
def gdown(q,i):
    """hand and rifle moved down by GD(i) pixels, smeared over the open shutter"""
    if not GD(i):return q
    acc=0
    for u in np.linspace(-.13,.13,25):
        d=max(0.,GD(i+u));k=int(d);f=d-k;w=lambda n:torch.cat([torch.zeros_like(q[...,:n,:]),q[...,:q.shape[-2]-n,:]],-2) if n else q;acc=acc+w(k)*(1-f)+w(k+1)*f
    return acc/25
def hdown(ha,i):
    """hearts leave the lowered bore and join their measured path at the target"""
    if not any(SH(b) for b in shots if 0<=i-b<14):return ha
    R,o=pose(i);j=int((i-life['times'][0])*2);yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij');W_=torch.full((H,W),1e-4,device=dev);DX=torch.zeros(H,W,device=dev);DY=DX.clone()
    for k,b in enumerate(life['hb']):
        b=int(b)
        if life['hZ'][k][j]<=0 or b not in TR0:continue
        X=life['hM'][k][j][:3,3];q=TR0[b];l_=float(q[11]) if len(q)>11 and q[11]>0 else 14.;w=max(0.,1-float((X-q[:3])@q[3:6])/l_);p=R.T@(X-o);p2=R.T@(X+goff(b)*w-o)
        if p[2]>-.12:continue
        u,v=960+F*p[0]/-p[2],540-F*p[1]/-p[2];u2,v2=960+F*p2[0]/-p2[2],540-F*p2[1]/-p2[2];g=torch.exp(-((xx-u2)**2+(yy-v2)**2)/(2*(14+.05*F/-p[2])**2));W_=W_+g;DX=DX+g*(u2-u);DY=DY+g*(v2-v)
    gx=(xx-DX/W_+.5)/W*2-1;gy=(yy-DY/W_+.5)/H*2-1;return TF.grid_sample(ha[None],torch.stack([gx,gy],-1)[None],mode='bilinear',align_corners=False)[0]
HU=lambda b,a:-.05+(TR[b][6]+.05)*(a+.5)*2 if a<0 else TR[b][6]+TR[b][7]*a      # free flight
LAST=lambda b:float(TR[b][11]) if len(TR[b])>11 and TR[b][11]>0 else 1e9
HD=lambda b,a:min(HU(b,a),LAST(b))
PH={'vegF':(noise(1170,1820,70,3),noise(1170,1820,58,12))}
AMP={'vegF':3.4}   # far wall only: single plants, small and slow. Everything nearer is real 3D wind
def sway(name,g,X,t):
    """bend from the root, tip late, gust front rolling through; each depth has its own period"""
    p=TF.grid_sample(PH[name][0],g[None],padding_mode='border',align_corners=False)[0,0]*6.;q=TF.grid_sample(PH[name][1],g[None],padding_mode='border',align_corners=False)[0,0]*6.
    w={'canopy':1.05,'vegN':.80,'vegF':.42,'glow':.80}[name]*24/24*.27;tip=(sm((g[...,1]+1.)*.9) if name=='canopy' else (.55+q*.35).clamp(.05,1.3))
    gust=.45+.75*sm(.5+.5*torch.sin(1.3*X[...,0]+.5*X[...,1]-.17*t+(1.7 if shot=='A' else .2)))
    lag=.9*tip;s=torch.sin(w*t+p*2-lag)+.42*torch.sin(2.17*w*t+q*3-1.6*lag)
    A=AMP[name]*tip*gust;dx=A*s+A*.8*(gust-.7);dy=.34*A*torch.sin(1.31*w*t+q*2.4-lag)
    for b in shots:                    # pressure of each shot, running outward
        if t<b:continue
        mu,ax=MZ[b];d=(X-T(mu));L=d.norm(dim=-1);k=t-b-L*.45;k=k.clamp(min=0);push=AMP[name]*.8*tip*torch.exp(-L/4.5)*k*torch.exp(-k/2.4);sd=torch.sign(torch.tanh((g[...,0]-.05)*4)+1e-4);dx=dx+push*sd;dy=dy-push*.35
    return torch.stack([dx/3640*2/(1.),dy/2340*2],-1)
FOG=T([.0032,.0225,.052]);SL=[noise(512,1024,c,40+k) for k,c in enumerate((5,7,9))]
def fogcol(X,o):
    d=X-o;d=d/d.norm(dim=-1,keepdim=True);f=T([math.sin(YAW)*1.,math.cos(YAW),.06]);f=f/f.norm();k=torch.exp(-((1-(d*f).sum(-1))/.075));return FOG*(AIRF+1.05*k[...,None])*(1-.55*sm((d[...,2]-.15)/.5))[...,None]
def fog(c,a,t,X,o,L=9.5,d0=2.2):
    k=(1-torch.exp(-((t-d0).clamp(min=0)/L)))[...,None];f=fogcol(X,o);return c*(1-k).permute(2,0,1)+(f*k).permute(2,0,1)*a
def slab(D,o,dist,t,k,dens):
    """drifting fog bank on a world plane: real parallax, own speed"""
    f=T([math.sin(YAW),math.cos(YAW),0]);o0=T(pc.CAM[a0+14][:3,3]);s=((o0+f*(dist)-T(o))@f)/((D@f).clamp(min=.05));s=s.clamp(min=.1);X=T(o)+D*s[...,None];r=T([math.cos(YAW),-math.sin(YAW),0]);u=((X-o0)@r);v=X[...,2]
    n=0
    for j,(sp,vs,sc) in enumerate(((.030,.004,9.),(-.017,.012,5.2))):
        g=torch.stack([(u+sp*(1+k*.5)*t+3.1*k)/sc,(v+vs*t)/(sc*.6)+.3*k],-1);n=n+TF.grid_sample(SL[(k+j)%3],g[None],padding_mode='reflection',align_corners=False)[0,0]*(1 if j==0 else .7)
    a=(sm(.42+1.5*n)*dens*(1-.75*sm((v-1.2)/3.)))*sm((s-.6)/1.5);sh=torch.sin(2.1*u+.7*v+.021*t+k)*torch.sin(.9*u+.35*v-.013*t);a=a*(1+.35*sh)
    return a[None],(fogcol(X,T(o))*(1.25+.5*sm(sh))[...,None]).permute(2,0,1)
def bank2(dst,D,o,dist,t,k,dens,keep=None):
    a,c=slab(D,o,dist,t,k,dens);a=up(a[None])[0]
    if keep is not None:a=a*keep
    return dst*(1-a)+up(c[None])[0]*a
def shafts(D,o,t):
    """moonlight through the canopy: slanted beams on two depths, each drifting and breathing on its own"""
    f=T([math.sin(YAW),math.cos(YAW),0]);r=T([math.cos(YAW),-math.sin(YAW),0]);o0=T(pc.CAM[a0+14][:3,3]);z=0
    for k,(dist,sc,sp,g) in enumerate(((11.,5.2,.010,1.),(6.5,3.1,-.016,.6))):
        s=((o0+f*dist-T(o))@f/((D@f).clamp(min=.05))).clamp(min=.1);X=T(o)+D*s[...,None];u=(X-o0)@r;v=X[...,2];q=u+.42*v
        n=TF.grid_sample(SL[k],torch.stack([(q+sp*t)/sc,torch.full_like(q,.21*k-.3+.0012*t)],-1)[None],padding_mode='reflection',align_corners=False)[0,0]
        z=z+g*sm((n-.04)*2.6)*sm((v+1.6)/3.2)*(1-.5*sm((v-2.6)/2.))*(.8+.2*math.sin(.05*t+2*k))
    return z
BGD=os.environ.get('BG_DIR');BGE=float(os.environ.get('BGE','1'))
RECAM=os.environ.get('RECAM')=='1';_OC={int(r[0]):r[1:].reshape(4,4) for r in np.loadtxt('E:/GreenScreen_3D/AE/head_check.csv',delimiter=',')};_MP={}
def _map(j,i,dep=None):
    """where the pixels of the new view i lie in the old view j (rotation only)"""
    x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);d=np.stack([(x-W/2)/F,-(y-H/2)/F,-np.ones_like(x)],-1)
    if dep is None:d=d@(_OC[j][:3,:3].T@pc.CAM[i][:3,:3]).T
    else:d=((d*dep[...,None])@pc.CAM[i][:3,:3].T+pc.CAM[i][:3,3]-_OC[j][:3,3])@_OC[j][:3,:3];d[...,2]=np.minimum(d[...,2],-1e-3)      # neighbour frame: the eye has moved, so go through the 3D point
    mx,my=(W/2+F*d[...,0]/-d[...,2]-.5).astype('f4'),(H/2-F*d[...,1]/-d[...,2]-.5).astype('f4');return mx,my,np.minimum(np.minimum(mx,W-1-mx),np.minimum(my,H-1-my))
def _rm(a,mx,my,mode):
    a=a.astype('f4')
    if a.ndim==2:return cv.remap(a,mx,my,cv.INTER_LINEAR,borderMode=mode)
    a=np.maximum(a,0);c=a/(a+.15);l_=cv.remap(c,mx,my,cv.INTER_LINEAR,borderMode=mode);o=np.clip(cv.remap(c,mx,my,cv.INTER_CUBIC,borderMode=mode),l_*.80,np.minimum(l_*1.25+.004,.9965));return .15*o/(1-o)      # filtered in a compressed scale: no black ring round hot points
def recam(a,i,get=None):
    """layers rendered with the unsmoothed camera: the position is the same, only the rotation differs, so the exact view is a per-pixel turn of the rays.
    the strip outside the old picture is taken from the rendered neighbour frames (get(j)), never mirrored where one of them has it"""
    if not RECAM:return a
    if i not in _MP:
        _MP.clear();m=_map(i,i);dep=None;f=Path(BGD)/f'{shot}_bg_{i:04d}.npz'
        if m[2].min()<0 and f.exists():dep=cv.medianBlur(_rm(np.nan_to_num(np.load(f)['z'].astype('f4'),posinf=300).clip(.05,300),m[0],m[1],cv.BORDER_REPLICATE),5).astype('f8')
        _MP[i]=[(i,*m)]+([(j,*_map(j,i,dep)) for j in [i+s*k for k in range(1,14) for s in(1,-1)] if a0<=j<a1] if dep is not None else [])
    mode=cv.BORDER_CONSTANT if get is None else cv.BORDER_REPLICATE;j,mx,my,e=_MP[i][0];o=_rm(a,mx,my,mode);w=np.clip(e/14,0,1).astype('f4')
    if get is None or w.min()>=1 or e.min()>=0:return o
    have=w.copy();acc=o*(w if a.ndim==2 else w[...,None])
    for j,mx,my,e in _MP[i][1:]:
        if have.min()>.999:break
        q=np.clip(e/14,0,1).astype('f4')*(1-have)
        if q.max()<=0:continue
        b=get(j)
        if b is None:continue
        acc=acc+_rm(b,mx,my,mode)*(q if a.ndim==2 else q[...,None]);have=have+q
    r=1-have;return acc+o*(r if a.ndim==2 else r[...,None])
def ext(n,i):
    """optional replacement background; the built-in plates are used for whatever is missing"""
    f=Path(BGD)/f'{n}_{i:04d}.npz' if BGD else None
    nf=Path(BGD+'_newcam')/f'{n}_{i:04d}.npz' if BGD else None      # frames rendered again with the smoothed camera are used as they are
    if nf is not None and nf.exists() and RECAM:q=np.load(nf);return T(np.nan_to_num(q['rgba'].astype('f4'))).permute(2,0,1).clamp(0,40),T(np.nan_to_num(q['z'].astype('f4'),posinf=1e3))
    if f is None or not f.exists():return None,None
    q=np.load(f);g=lambda k,mx:(lambda j:(np.nan_to_num(np.load(Path(BGD)/f'{n}_{j:04d}.npz')[k].astype('f4'),posinf=1e3).clip(0,mx) if (Path(BGD)/f'{n}_{j:04d}.npz').exists() else None))
    return T(recam(np.nan_to_num(q['rgba'].astype('f4')).clip(0,40),i,g('rgba',40))).permute(2,0,1).clamp(0,40),T(recam(np.nan_to_num(q['z'].astype('f4'),posinf=1e3),i,g('z',1e3)))
def noise_at(X,t):
    """slow breathing of the blooms; the phase belongs to the place in the world, so neighbours differ"""
    ph=(X*T([1.7,2.3,2.9])).sum(-1);ph=ph+2*torch.sin(X[...,0]*1.1+X[...,1]*.8);return (.74+.46*torch.sin(.115*t+ph)+.14*torch.sin(.27*t+2*ph)).clamp(min=.12)[None]
AIR={k:float(os.environ.get(k.upper(),v)) for k,v in dict(hazeF=1.,hazeM=1.,hazeN=1.,dustF=1.,dustN=1.).items()}      # strength of every air layer, separate
def air(z,name,i):
    """optional layers of AE/life: <shot>_hazeF/M/N, <shot>_dustF/N, premultiplied rgba. Order in depth: hazeF behind plants, hazeM and dustF before the swarm, hazeN and dustN behind the hands"""
    q,zq=npz(f'{shot}_{name}',i)
    if q is None or AIR[name]<=0:return z
    if name in('hazeM','dustF') and AIRH:q=AIRH[0](q,zq)
    return over(z,q*AIR[name])
AIRH=[]
LIFE2=os.environ.get('LIFE2')=='1'         # final butterflies / seeds / dust / haze of AE/life/plates, answered by every shot
if LIFE2:
    import sys as _s;_s.path.insert(0,'E:/GreenScreen_3D/AE/life');import life_comp as LC
from destripe import destripe
LIFE3=os.environ.get('LIFE3')=='1'              # particle layers of AE/life/v3: already on the smoothed camera, motion blur inside, no masks
if LIFE3:LC.P='E:/GreenScreen_3D/AE/life/v3/plates/'
LG=dict(hazeB=.55,hazeF=.7,hazeM=.7,hazeN=.6)
def life2(z,where,i,hold=None):
    for n in LC.ORDER[where]:
        f=Path(LC.P)/shot/n/'npz'/f'{n}_{i:04d}.npz'
        if not f.exists() or (LIFE3 and shot=='B' and n=='flyF'):continue      # that one butterfly sat across the scope
        q=LC.layer(shot,n,i);c=q['rgba'].copy()
        if 'glow' in q:c[...,:3]+=q['glow']*LC.flash_gain(shot,i,q['dist'])[...,None]
        k_=Path(f"thin/{shot}_{n}_{i:04d}.npz")
        if pc.rp.V3 and not LIFE3 and k_.exists():c=c*cv.GaussianBlur(np.load(k_)["keep"].astype("f4"),(0,0),1.)[...,None]
        if LIFE3 and n.startswith('fly'):c=destripe(np.ascontiguousarray(c.astype('f4')))[0]
        if not LIFE3:c=recam(c,i);q['z']=recam(np.clip(np.nan_to_num(q['z']),-1e3,1e3),i)
        if pc.rp.V3 and not LIFE3 and n.startswith('seed'):
            zq=T(np.clip(q['z'],0,60));m_=(T(c[...,3])>.02)&(zq>.05)&(zq<59);zq=fill(zq[None,None],m_.float()[None,None])[0,0].clamp(.2,60);c=streak(T(c).permute(2,0,1).clamp(0,40),flow(zq,i),.62,2.2).permute(1,2,0).cpu().numpy()
        c=T(c).permute(2,0,1).clamp(0,40)*LG.get(n,1.)*({'hazeB':0.,'hazeF':0.,'hazeM':.35,'hazeN':.6}.get(n,1.) if BGAIR==0 else 1.)
        if hold is not None and n not in('hazeB','hazeF'):c=hold(c,T(np.clip(q['z'],-1e3,1e3)))
        z=over(z,c)
    return z
LIFE=Path(os.environ.get('LIFE_DIR',str(P)))      # butterfly / particle layers can come from another folder, e.g. AE/life/plates
def npz(n,i):
    f=(LIFE if any(k in n for k in('fly','haze','dust')) and (LIFE/f'{n}_{i:04d}.npz').exists() else P)/f'{n}_{i:04d}.npz'
    if pc.rp.V2 and ((E/('platesP'+pc.rp.PV+('/cam_old' if os.environ.get('OLDCAM')=='1' else ''))/f.name).exists() or (pc.rp.V3 and n in('hands','handsfl'))):f=E/('platesP'+pc.rp.PV+('/cam_old' if os.environ.get('OLDCAM')=='1' else ''))/f.name      # second version of a layer wins
    if n in('hands','handsfl') or n.endswith('_hearts'):f=E/'platesP5'/f'{n}_{i:04d}.npz'
    if n in('hands','handsfl') and (E/'platesM1'/f'{n}_{i:04d}.npz').exists():f=E/'platesM1'/f'{n}_{i:04d}.npz'
    if n=='rope':f=E/'platesMR'/f'hands_{i:04d}.npz'
    if not f.exists():return None,None
    q=np.load(f);return T(np.nan_to_num(q['rgba'].astype('f4'))).permute(2,0,1).clamp(0,40),T(q['z'].astype('f4'))
LUT=T(np.load(E/'agx.npy')).permute(3,0,1,2)[None]
def agx(x):
    l=((torch.log2(x.clamp(min=2**-13))+13)/19).clamp(0,1)*2-1;return TF.grid_sample(LUT,l.permute(1,2,0)[None,None],align_corners=True,mode='bilinear')[0,:,0]
grey=np.load(E/'agx.npy')[np.arange(65),np.arange(65),np.arange(65)].mean(1);gx=np.exp2(np.linspace(-13,6,65));gx[0]=0
def png(d,i):
    v=cv.imread(str(R3/d/f'{i:04d}.png'),-1).astype('f4')/255;v=np.dstack([np.interp(v[...,2-k],grey,gx) for k in range(3)]+[v[...,3]]);v[...,:3]*=v[...,3:];return T(v).permute(2,0,1)
over=lambda b,f:b*(1-f[3:])+f[:3]
def build():
    if not (P/f'{shot}_rock_{REF[0]:04d}.npz').exists():print('NO SET PLATES for',shot,'- mist only until bgq arrives');return None
    return {'rock':[Plate('rock',r) for r in REF],'vegF':[Plate('veg',r,8.7,60) for r in REF]}
GAIN={'rock':(.55,.74,.92),'vegF':(.62,.86,1.02),'vegN':(.40,.47,.50),'canopy':(.34,.40,.45),'glow':(.72,.80,1.),'falls':(.60,.80,1.02)}
def push(X,t):
    out=np.zeros(3)
    for b,q in TR.items():
        if t<b:continue
        d=X-q[:3];al=d@q[3:6]
        if al<0:continue
        s_=d-q[3:6]*al;r=np.linalg.norm(s_)+1e-4;k=max(0,t-b-al/q[7]);out+=s_/r*.16*math.exp(-r/.35)*(1-math.exp(-k/1.1))*math.exp(-k/9.)
    return out
SPN=int(os.environ.get('SPN','170'));rs=np.random.default_rng(5);SP=[]
for n in range(SPN):
    i=rs.integers(a0,a1);z=rs.uniform(.9,10.);R,o=pc.CAM[i][:3,:3],pc.CAM[i][:3,3];SP.append((R@np.array([(rs.uniform(-100,2020)-960)*z/F,(540-rs.uniform(-60,1140))*z/F,-z])+o,rs.uniform(0,6.28,4),float(np.exp(rs.normal(-.25,.62))),rs.random()))
def spores(i,sh):
    img=np.zeros((H,W,3),'f4')
    def pr(X,t):R,o=pose(t);p=R.T@(X-o);return (960+F*p[0]/-p[2],540-F*p[1]/-p[2],-p[2]) if p[2]<-.25 else None
    for X,ph,s,k in SP:
        f=lambda t:X+np.array([.09*math.sin(.07*t+ph[0])+.012*(t-a0)*math.cos(ph[3]),.07*math.cos(.06*t+ph[1]),.06*math.sin(.05*t+ph[2])+.006*(t-a0)])+push(X,t)
        u,v=pr(f(i-sh/2),i-sh/2),pr(f(i+sh/2),i+sh/2)
        if not u or not v or not(-60<u[0]<W+60 and -60<u[1]<H+60):continue
        z=u[2];b=(.5+.5*math.sin(.16*i*s+ph[3]))**2 if k<.35 else .5;rad=max(1.1,3.2*s/z+7.5*abs(1/z-.6));e=(.9 if k<.35 else .22)*b/(rad*rad)*math.exp(-z/9.);L=math.hypot(u[0]-v[0],u[1]-v[1]);e/=1+L/(2*rad)
        c=(.50,.78,.66) if k<.2 else (.95,.70,.42) if k<.34 else (.50,.64,.78);r=int(rad*3+L/2+3);cx,cy=(u[0]+v[0])/2,(u[1]+v[1])/2;x0,x1,y0,y1=max(0,int(cx-r)),min(W,int(cx+r)),max(0,int(cy-r)),min(H,int(cy+r))
        if x1<=x0 or y1<=y0:continue
        yy,xx=np.mgrid[y0:y1,x0:x1];dx,dy=v[0]-u[0],v[1]-u[1];q=np.clip(((xx-u[0])*dx+(yy-u[1])*dy)/max(L*L,1e-3),0,1);d=np.hypot(xx-u[0]-q*dx,yy-u[1]-q*dy);img[y0:y1,x0:x1]+=(np.exp(-(d/rad)**2*1.6)*e*4.2)[...,None]*np.array(c)
    return T(img).permute(2,0,1)
D_C=lambda D:up((D/(-(D@T(R0_[0]))[...,2:])).permute(2,0,1)[None])[0].permute(1,2,0);R0_=[None]
def stroke(img,A,B,wa,wb,ka,kb,c):
    """soft tapered light line between two pixels"""
    H_,W_=img.shape[:2];L=math.hypot(B[0]-A[0],B[1]-A[1]);r=3*max(wa,wb)+2;x0,x1=int(max(0,min(A[0],B[0])-r)),int(min(W_,max(A[0],B[0])+r));y0,y1=int(max(0,min(A[1],B[1])-r)),int(min(H_,max(A[1],B[1])+r))
    if x1<=x0 or y1<=y0:return
    yy,xx=np.mgrid[y0:y1,x0:x1];dx,dy=B[0]-A[0],B[1]-A[1];q=np.clip(((xx-A[0])*dx+(yy-A[1])*dy)/max(L*L,1e-3),0,1);d=np.hypot(xx-A[0]-q*dx,yy-A[1]-q*dy);w=wa+(wb-wa)*q;img[y0:y1,x0:x1]+=(np.exp(-(d/w)**2)*(ka+(kb-ka)*q))[...,None]*np.asarray(c)
def tracer(i,sh):
    """speed lives here, not in the heart: thin light line, cooling after-image, glitter shed on the way, a thread of smoke"""
    img=np.zeros((H,W,3),'f4');smk=np.zeros((H,W,3),'f4');R,o=pose(i)
    def pr(X):p=R.T@(X-o);return (960+F*p[0]/-p[2],540-F*p[1]/-p[2],-p[2]) if p[2]<-.12 else None
    for b,q in TR.items():
        a=i-b;mu,u,ax=q[:3],q[3:6],q[8:11]
        if a<0 or a>13:continue
        g=np.random.default_rng(5000+b);side=np.cross(u,[0,0,1.]);side/=np.linalg.norm(side);upv=np.cross(side,u)
        if a<=5:
            h=min(HU(b,a)-(.05 if a==0 else .42),LAST(b));t0=max(.015,HU(b,a)-q[7]*.62-.2)
            if t0>=h or a>0:continue
            E_=np.linspace(0,1,14)
            for off,kk,ww in((0,1.,1.),(g.uniform(.004,.010),.45,.55),(-g.uniform(.004,.012),.32,.5)):
                P_=[pr(mu+u*(t0+(h-t0)*e)+(side*off+upv*off*.6)*(1-.5*e)) for e in E_]
                for m in range(13):
                    if P_[m] and P_[m+1]:
                        e=E_[m+1];w=lambda p,e:max(.75,(.0016+.0062*e**2)*F/p[2]*ww);k0,k1=[(1.7 if a else 0.)*kk*(e_**2.2)*math.exp(-P_[m+1][2]/11.) for e_ in(E_[m],e)];stroke(img,P_[m],P_[m+1],w(P_[m],E_[m]),w(P_[m+1],e),k0,k1,(1.,.09+.30*e**5,.40+.10*e**5))
        for n in range(3):            # after-image of the line, cooling to violet for two frames
            if a==1:
                d0,d1=sorted(g.uniform(.05,min(9,HD(b,a-1)+.1),2));A,B=pr(mu+u*d0),pr(mu+u*d1)
                if A and B:stroke(img,A,B,.8,.8,.02,.16*math.exp(-1.1*(a-1)),(.75,.05,.55))
        for n in range(60):           # glitter falls out of the flight line, each speck with its own size, life and drift
            d=.25+min(7,LAST(b)*.8)*g.random()**1.5;tb=max(0,(d-q[6])/q[7]);life_=.9+2.9*g.random()**1.7;v=side*g.normal()*.05+upv*g.normal()*.04+u*g.uniform(.12,.75);siz=.0011+.0046*g.random()**3.2;br=.25+2.3*g.random()**3;ph=g.uniform(0,6.28);ag=a-tb+g.uniform(-.3,.3)
            if ag<0 or ag>life_:continue
            f=lambda x:mu+u*d+v*(1-math.exp(-.55*x))/.55+(side*math.sin(.9*x+ph)+upv*math.cos(.7*x+ph))*.006*x**.6-np.array([0,0,.0017])*x*x
            A,B=pr(f(max(0,ag-.55))),pr(f(ag))
            if not A or not B:continue
            c=1-ag/life_;foc=1.1*abs(1/A[2]-.9);w=max(.8,siz*F/A[2])+foc;k=br*c**1.7*(.55+.45*math.sin(2.1*i+ph))*min(1,(siz*F/A[2]+.8)**2/(w*w)*1.3)*math.exp(-A[2]/12.);stroke(img,A,B,w*.35,w,k*.05,k*.9,(1.,.05+.42*c**3,.34+.24*c**2))
        if 0<=a<=12:                  # thread of smoke along the line, widening and curling
            N=26;top=min(HD(b,a),4.6);prev=None
            for n in range(N):
                d=.06+(top-.06)*(n/N)**1.5;ag=a-max(0,(d-q[6])/q[7]);
                if ag<0:break
                X=mu+u*d+(side*math.sin(3.1*d+.35*ag+b)+upv*math.cos(2.3*d+.3*ag))*.0045*ag+np.array([0,0,.0022])*ag;p=pr(X)
                if p and prev:
                    w=(.0045+.0042*ag)*F/p[2];k=.17*math.exp(-ag/4.)*(.55+.45*math.sin(7.*d+b+.4*ag))*min(1,24/w);stroke(smk,prev,p,w,w,k,k,(1,1,1))
                prev=p
    j=int((i-life['times'][0])*2)
    for k in range(NM,len(life['hb'])):
        z1=life['hZ'][k][j]
        if z1<=0 or life['hZ'][k][j-1]<=0:continue
        b_=int(life['hb'][k]);o_=goff(b_)*max(0.,1-(i-b_)/12.) if b_ in TR0 and SH(b_) else 0.;A,B=pr(life['hM'][k][j-1][:3,3]+o_),pr(life['hM'][k][j][:3,3]+o_)
        if A and B and i-life['hb'][k]>1:L_=math.hypot(A[0]-B[0],A[1]-B[1]);q_=min(1,5/max(L_,1e-3));A=(B[0]+(A[0]-B[0])*q_,B[1]+(A[1]-B[1])*q_,A[2])
        if A and B:w=max(.75,z1*.24*F/B[2]);stroke(img,A,B,w*.3,w,  .0,.20*math.exp(-.55*(i-life['hb'][k])),(1.,.10,.40))
    return T(img).permute(2,0,1),T(np.clip(smk[...,:1],0,.45)).permute(2,0,1)
def muzzle(i,sh):
    """behind the gun: tapered cooling sparks of different length and depth, soft bore light; a thin smoke thread keeps following the gun"""
    fl=np.zeros((H,W,3),'f4');smk=np.zeros((H//2,W//2),'f4');R,o=pose(i)
    def pr(X,t=i):R,o=pose(t);p=R.T@(X-o);return np.array([960+F*p[0]/-p[2],540-F*p[1]/-p[2],max(.05,-p[2])])
    for b in shots:
        a=i-b
        if 0<=a<=3:
            g=np.random.default_rng(300+b);mu,ax=MZ[b];s1=np.cross(ax,[0,0,1.]);s1/=np.linalg.norm(s1);s2=np.cross(ax,s1)
            for n in range(int(g.integers(7,17))):
                th=g.uniform(0,6.28);cone=g.uniform(.26,.75);v=ax*g.uniform(.10,.42)+(s1*math.cos(th)+s2*math.sin(th))*cone*.26;lf=g.uniform(.6,3.2);ag=a+g.uniform(0,.9)
                if ag>lf:continue
                w1,w2=g.uniform(1.6,3.6,2);p1,p2=g.uniform(0,6.28,2);cu=g.uniform(.006,.022);dr=g.uniform(.9,1.9)
                f=lambda t:mu+v*(1-math.exp(-dr*t))/dr*1.15+(s1*math.sin(w1*t+p1)+s2*math.sin(w2*t+p2)-s1*math.sin(p1)-s2*math.sin(p2))*cu-np.array([0,0,.011])*t*t
                P_=[pr(f(q)) for q in np.linspace(max(0,ag-sh*g.uniform(.35,.95)),ag+sh*.4,6)];w=(.65+1.9*g.random()**3)*1.05/P_[-1][2];k=(1-ag/lf)**1.4*(.10+1.3*g.random()**3);c=np.array([1.,.09+.24*(1-ag/lf)**2,.20+.16*(1-ag/lf)]);X=np.array(P_)[:,:2]
                x0,x1=int(max(0,X[:,0].min()-9)),int(min(W,X[:,0].max()+10));y0,y1=int(max(0,X[:,1].min()-9)),int(min(H,X[:,1].max()+10))
                if x1<=x0 or y1<=y0:continue
                yy,xx=np.mgrid[y0:y1,x0:x1];best=0
                for m in range(5):
                    d=X[m+1]-X[m];q=np.clip(((xx-X[m,0])*d[0]+(yy-X[m,1])*d[1])/max(1e-3,d@d),0,1);u=(m+q)/5;best=np.maximum(best,np.exp(-(np.hypot(xx-X[m,0]-q*d[0],yy-X[m,1]-q*d[1])/(w*(.25+.75*u)))**2)*(.06+.94*u**1.5))
                fl[y0:y1,x0:x1]+=(best*k)[...,None]*c
        if 0<=a<=14:
            g=np.random.default_rng(800+b);mu,ax=MZ[b]
            for n in range(5):
                ag=a+.25*n;X=mu+ax*(.05+.16*(1-math.exp(-ag*.5)))+np.array([.012*math.sin(ag*.6+n),.0,.010*ag])+g.normal(size=3)*.012*ag**.7;p=pr(X);rad=(.020+.013*ag)*F/p[2]/2;k=.13*min(1,ag/1.2)*math.exp(-ag/5.5)*min(1,max(0,(p[2]-.75)/.5))*min(1,60/rad)
                x0,x1=int(max(0,p[0]/2-3*rad)),int(min(W//2,p[0]/2+3*rad));y0,y1=int(max(0,p[1]/2-3*rad)),int(min(H//2,p[1]/2+3*rad))
                if x1<=x0 or y1<=y0:continue
                yy,xx=np.mgrid[y0:y1,x0:x1];d2=((xx-p[0]/2)**2+(yy-p[1]/2)**2)/rad**2;wv=.62+.38*np.sin(xx/rad*2.3+n+ag*.5)*np.sin(yy/rad*2.9-ag*.7+b);smk[y0:y1,x0:x1]+=2.6*math.exp(-ag/2.6)*k*np.exp(-d2)*np.clip(wv*1.5-.35,0,2)
    for b in shots:
        a=i-b
        if not 1<=a<=6:continue
        mu,ax=MZ[b];s1=unit(np.cross(ax,[0,0,1.]));s2=np.cross(s1,ax);rr=.030+.050*(1-math.exp(-a/2.));ds=.13+.20*(1-math.exp(-a/2.6));k=.30*math.exp(-(a-1)/1.7);th=np.linspace(0,6.2832,41);hx=16*np.sin(th)**3/17;hy=(13*np.cos(th)-5*np.cos(2*th)-2*np.cos(3*th)-np.cos(4*th))/17;P=[pr(mu+ax*(ds+.006*math.sin(5*t_+b))+(s1*x_+s2*y_)*rr*(1+.05*math.sin(3*t_+a+b))+np.array([0,0,.004*a])) for x_,y_,t_ in zip(hx,hy,th)];w=(.0042+.0022*a)*F/P[0][2]/2;tm=np.zeros((H//2,W//2,1),'f4')
        for A,B,t_ in zip(P[:-1],P[1:],th):kk=k*(.62+.38*math.sin(4*t_+1.3*a+b));stroke(tm,A[:2]/2,B[:2]/2,w,w,kk*.42,kk*.42,(1.,))
        smk+=np.minimum(tm[...,0],k)
    p=pr(MZ[i][0]);e=[1.,.20,.74,.56,.16][i%5] if (i<100 or i<274) else 0
    yy,xx=np.mgrid[0:H,0:W].astype('f4');r2=(xx-p[0])**2+(yy-p[1])**2;s=58/p[2];g=np.random.default_rng(i);an=g.uniform(0,3.14);u=(xx-p[0])*math.cos(an)+(yy-p[1])*math.sin(an);v=-(xx-p[0])*math.sin(an)+(yy-p[1])*math.cos(an);q=g.uniform(.6,1.25)
    a_=min([i-b for b in shots if b<=i] or [9]);gb=np.random.default_rng(70+i);th=np.arctan2(yy-p[1],xx-p[0]);r_=np.sqrt(r2);bu=0
    if a_==0:
        b0=i-a_;gb=np.random.default_rng(910+b0);big=gb.uniform(.7,1.35);mu,ax=MZ[b0];s1=np.cross(ax,[0,0,1.]);s1/=np.linalg.norm(s1);s2=np.cross(ax,s1);yh,xh=np.mgrid[0:H//2,0:W//2].astype('f4')*2;nz=[np.asarray(noise(H//2,W//2,c,910+b0*3+a_+7*k)[0,0].cpu())*2 for k,c in enumerate((34,40,85))]
        wx=xh+nz[0]*s*.20+nz[2]*s*.05;wy=yh+nz[1]*s*.20-nz[2]*s*.05;den=0
        for n in range(int(gb.integers(7,13))):
            th_=gb.uniform(0,6.28);dd=.060*gb.random()**1.3*big;off=gb.uniform(0,.42)*dd+.004;c0=pr(mu+ax*(dd+.10*a_)+(s1*math.cos(th_)+s2*math.sin(th_))*off+np.array([0,0,.008*a_]));rd=gb.uniform(.007,.015)*big*(1-.35*dd/.07)*(1+.8*a_)*F/c0[2];v2=pr(mu+ax*(dd+.10*a_+.05));dx,dy=v2[0]-c0[0],v2[1]-c0[1];l_=math.hypot(dx,dy)+1e-3;dx/=l_;dy/=l_
            uu=(wx-c0[0])*dx+(wy-c0[1])*dy;vv=-(wx-c0[0])*dy+(wy-c0[1])*dx;den=den+gb.uniform(.4,1.)*np.exp(-(uu/(rd*1.7))**2-(vv/(rd*.85))**2)
        den=den*np.exp(.9*nz[2]+.5*nz[1])*[.62,.075,.02][a_];den=cv.GaussianBlur(den.astype('f4'),(0,0),1.6+1.8*a_);hot=den**2.2;fb=den[...,None]*np.array([.62,.035,.22])+hot[...,None]*np.array([1.1,.42,.62])
        air_=np.exp(-((xh-p[0])**2+(yh-p[1])**2)/(s*1.15*big)**2);fb=fb+np.clip(air_,0,2)[...,None]*np.array([.13,.010,.055]);fl+=cv.resize(fb.astype('f4'),(W,H),interpolation=cv.INTER_CUBIC).clip(0)
    core=e*(1.7*np.exp(-r2/(s*.27*q)**2)+.045*np.exp(-r2/(s*1.3)**2));fl+=core[...,None]*np.array([1.,.07,.42])
    return T(fl).permute(2,0,1),up(T(np.clip(smk,0,.5))[None,None])[0]
HUE={'yellow':((1.,.78,.05),(1.,.93,.42)),'green':((.12,1.,.08),(.62,1.,.40)),None:((1.,.10,.42),(1.,.45,.66))}
TRH={int(q[0]):q[1:] for q in life['trackH']}
HITS=[(b,b+(q[11]-q[6])/q[7],pc.rp.PLAN[b][2]) for b,q in TRH.items() if pc.rp.PLAN[b][0]!='air']
def hitpos(b,h,t):
    q=pc.rp.PLAN[b];return pc.rp.target(b,t) if q[0]=='hull' else pc.rp.target(b,h)
def ember(q,ra,i):
    R,o=pose(i);yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij');c=ra[:3];pk=sm((torch.minimum(c[0],c[2]*1.5)-c[1]*1.12)/(c.amax(0)*.16+1e-4))[None]
    pk=gauss(TF.max_pool2d(pk[None],3,1,1),.8)[0].clamp(0,1)
    for b,g0 in((268,None),(272,0.)):
        X=hitpos(b,0,i);p=R.T@(X-o)
        if p[2]>-.4:continue
        u,w,r=960+F*p[0]/-p[2],540-F*p[1]/-p[2],(1.55 if b==268 else 1.3)*F/-p[2];d=((xx-u)**2+(yy-w)**2).sqrt()/r;k=pk*(1-sm((d-.75)/.25))[None]
        if b==268:X2=hitpos(272,0,i);p2=R.T@(X2-o);d2=((xx-(960+F*p2[0]/-p2[2]))**2+(yy-(540-F*p2[1]/-p2[2]))**2).sqrt();k=k*(d*r<d2)[None]
        else:X2=hitpos(268,0,i);p2=R.T@(X2-o);d2=((xx-(960+F*p2[0]/-p2[2]))**2+(yy-(540-F*p2[1]/-p2[2]))**2).sqrt();k=k*(d*r<=d2)[None]
        ag=max(0.,i-273.3);g=0. if g0==0. else torch.exp(-ag*(.12+.30*d.clamp(0,1)[None]));n=q[1:2]/(1+q[1:2]/.05)      # outer petals first, the heart of the flower last
        dead=n*T([.95,1.,1.35])[:,None,None];q=torch.cat([q[:3]*(1-k)+k*(q[:3]*g+dead*(1-g)),q[3:]])
    return q
def bursts(i,sh):
    """what lands where a heart hits: sparks thrown in a few uneven jets, heavy ones fall and bounce, tails follow their speed; light seeds rise with the butterflies (those are in the raid render)"""
    fl=np.zeros((H,W,3),'f4');cl=np.zeros((H//2,W//2,4),'f4');lam=[];R,o=pose(i)
    def pr(X):p=R.T@(X-o);return (960+F*p[0]/-p[2],540-F*p[1]/-p[2],-p[2]) if p[2]<-.4 else None
    def blob(c,rad,k,col_):
        x0,x1,y0,y1=int(max(0,c[0]-3*rad)),int(min(W,c[0]+3*rad)),int(max(0,c[1]-3*rad)),int(min(H,c[1]+3*rad))
        if x1<=x0 or y1<=y0:return
        yy,xx=np.mgrid[y0:y1,x0:x1];fl[y0:y1,x0:x1]+=(np.exp(-((xx-c[0])**2+(yy-c[1])**2)/rad**2)*k)[...,None]*col_
    G0=np.array([0,0,-.0170/2])
    for b,h,col in HITS:
        if b==272:continue
        a=i-h+.35
        if a<0 or a>26:continue
        X=hitpos(b,h,i);kind=pc.rp.PLAN[b][0];c0,c1=map(np.array,HUE[col]);c=pr(X)
        if not c:continue
        px=F/c[2];g=np.random.default_rng(4100+b);wd=TRH[b][3:6];hull=col is None;big=1.6 if kind!='swing' else 1.
        if hull:k=math.exp(-a/1.6);blob(c,.05*px*big,1.0*k,c1);blob(c,.26*px,.10*k,c0);lam.append((X-wd*.4,c0*1.1*math.exp(-a/3.)))
        else:k=math.exp(-a/.6);blob(c,.045*px*big,2.2*k,c1);blob(c,.15*px,.22*k,c0);lam.append((X-wd*.4,c0*4.5*math.exp(-a/2.2)))
        floor=(X[2]-1.12) if kind=='crew' else None;back=-wd if hull else wd
        J=[unit(g.normal(size=3)+back*(1.3 if hull else .5)+np.array([0,0,.5])) for _ in range(5)];JW=g.dirichlet(np.ones(5)*.8)
        for n in range(26 if hull else 64):              # sparks
            d=unit(J[g.choice(5,p=JW)]+g.normal(size=3)*g.choice([.12,.30,.9]));sp=.045*math.exp(g.normal()*.75)*(1.5 if n%7==0 else 1.)*big;lf=2.+13*g.random()**2.2;dr=g.uniform(.05,.16);born=g.uniform(0,.5) if n%3 else g.uniform(0,2.2);x=a-born
            if x<0 or x>lf:continue
            V=d*sp;hv=g.uniform(.6,1.3)
            def f(t):
                q=X+V*(1-math.exp(-dr*t))/dr+G0*hv*t*t
                if floor is not None and q[2]<floor:q[2]=floor+abs(math.sin((floor-q[2])*3.2))*.11*math.exp(-(floor-q[2])*1.4)
                if hull and (q-X)@back<.02:q=q+back*(.02-(q-X)@back)*1.35
                return q
            tail=min(x,g.uniform(.25,1.15));P=[pr(f(t)) for t in np.linspace(x-tail,x,4)]
            if None in P:continue
            q=1-x/lf;w=max(.62,(.0022+.0065*g.random()**4)*F/P[-1][2]*big);br=(.35+2.4*g.random()**3)*q**1.5*(.55+.45*math.sin(5*x+n)**2);cc=c0*(1-.45*q**2)+c1*.45*q**2
            for m in range(3):stroke(fl,P[m],P[m+1],w*(.3+.23*m),w*(.3+.23*(m+1)),br*(m/3)**1.6,br*((m+1)/3)**1.6,cc)
        if not hull:
            BX=lambda x:pc.rp.fling(b,h,wd,max(0,x))
            for n in range(50 if pc.rp.V2 else 110):                         # seeds: each its own size and life, carried up by the same air as the butterflies
                t0=g.uniform(1.4,6.5);ag=a-t0;lf=g.uniform(5,20)
                if ag<0 or ag>lf:continue
                d=g.normal(size=3)*np.array([.17,.17,.46]);V=g.normal(size=3)*.035+wd*g.uniform(0,.08);ph=g.uniform(0,6.28,3);b0=BX(t0);f=lambda x:b0+d+V*(1-math.exp(-.3*x))/.3+np.array([.05*math.sin(.35*x+ph[0]),.05*math.sin(.3*x+ph[1]),.011*x+.03*math.sin(.5*x+ph[2])]);A,B=pr(f(max(0,ag-sh))),pr(f(ag))
                if not A or not B:continue
                q=min(1,ag/.6)*(1-ag/lf);w=max(.70,(.003+.010*g.random()**5)*F/B[2]);br=(.25+1.3*g.random()**4)*q*(.6+.4*math.sin(.9*ag+ph[0]));stroke(fl,A,B,w,w,br,br,c0*(1-.25*q)+c1*.25*q)
        if a<9:                                          # a breath of coloured dust
            for n in range(7):
                d=g.normal(size=3)*np.array([1,1,.8]);p=pr(X+d*(.10+.13*(1-math.exp(-a/2.5)))+back*.06*a+np.array([0,0,.006*a]))
                if not p:continue
                rad=(.10+.045*a**.8)*g.uniform(.7,1.3)*F/p[2]/2;k=(.045 if hull else .075)*math.exp(-a/3.)*min(1,(a+.4)/1.);x0,x1,y0,y1=int(max(0,p[0]/2-2.6*rad)),int(min(W//2,p[0]/2+2.6*rad)),int(max(0,p[1]/2-2.6*rad)),int(min(H//2,p[1]/2+2.6*rad))
                if x1<=x0 or y1<=y0:continue
                yy,xx=np.mgrid[y0:y1,x0:x1];nz=np.sin(xx/rad*3.1+n*2.1)*np.sin(yy/rad*2.7+n)*.35+np.sin(xx/rad*6.7-yy/rad*4.+n)*.18;m=k*np.exp(-((xx-p[0]/2)**2+(yy-p[1]/2)**2)/rad**2)*np.clip(.75+nz,0,1.4);old=cl[y0:y1,x0:x1];cl[y0:y1,x0:x1]=old*(1-m[...,None])+np.dstack([m*(c0[q_]*(.08+.6*math.exp(-a/2.2))+[.010,.022,.030][q_]) for q_ in range(3)]+[m])
    return T(fl).permute(2,0,1),up(T(cl).permute(2,0,1)[None])[0],lam
unit=lambda v:v/np.linalg.norm(v)
AXP=None
def axolotl(i):
    """shot B: the rig keeps playing far away in front of the falls (own 3D frames f230-257), small, circling after a butterfly"""
    if shot!='B':return None
    f=R3/f'Flight/rgba/{min(257,230+i-a0):04d}.png';v=cv.imread(str(f),-1);v=(v/257.).round().astype('u1') if v.dtype==np.uint16 else v
    a=v[...,3].astype('f4')/255;q=(a>.5);yy,xx=np.nonzero(q);cx,cy=xx.mean(),yy.mean();c=np.dstack([np.interp(v[...,2-k]/255.,grey,gx) for k in range(3)]).astype('f4')
    y=c.mean(2);sol=np.clip((a-.35)/.5,0,1);a=a*(sol+(1-sol)*.15);c=c*np.array([.34,.27,.36],'f4')*(.45+.6*np.clip((y-.36)/.6,0,1))[...,None]+np.array([.004,.020,.032],'f4')
    t=i-a0;R0,o0=pc.CAM[274][:3,:3],pc.CAM[274][:3,3];z=6.5;px,py=AXO;X=R0@np.array([(px-960)*z/F+.75*math.sin(.19*t+.6),(540-py)*z/F+.30*math.cos(.23*t)+.012*t,-z+.5*math.cos(.19*t+.6)])+o0
    R,o=pose(i);p=R.T@(X-o)
    if p[2]>-.5:return None
    u,w=960+F*p[0]/-p[2],540-F*p[1]/-p[2];k=150/400.*6.5/-p[2];M=np.array([[-k,0,u+k*cx],[0,k,w-k*cy]]);pr=cv.GaussianBlur(np.dstack([c*a[...,None],a]),(0,0),.42/k)
    return T(cv.warpAffine(pr,M,(W,H),flags=cv.INTER_LINEAR)).permute(2,0,1),-p[2],(u,w)
sm_=lambda x:float(np.clip(x,0,1))**2*(3-2*float(np.clip(x,0,1)))
def axolotl3(i):
    """the approved animal (Leap/v3/preview_rgba). f260-280 it plays on the after deck of the ship, then it jumps from there towards us and leaves low on the left, where f288 picks it up"""
    seq={281:252,282:253,283:253,284:254,285:254,286:255,287:255};fr=230+min(i-260,21) if i<281 else seq[i];v=cv.imread(str(R3/f'Leap/{AXV}/out1080/rgba/{fr:04d}.png'),-1).astype('f4')/255
    v[...,:3]*=(AXGN[fr-230][::-1] if AXV!='v3' else 1.);a=v[...,3];ys,xs=np.nonzero(a>.5);cx,foot=(xs.min()+xs.max())/2,ys.max();h=np.ptp(np.nonzero(cv.imread(str(R3/f'Leap/{AXV}/out1080/rgba/0240.png'),-1)[...,3]>127)[0]);hh=h if i<281 else np.ptp(ys)
    al=np.maximum(a,1e-3);c=np.dstack([np.interp(np.clip(v[...,2-k],0,1),grey,gx) for k in range(3)]).astype('f4');y=c.mean(2);sol=np.clip((a-.35)/.5,0,1);a=np.clip((a-.40)/.55,0,1)
    c=(y[...,None]+(c-y[...,None])*1.12)*np.array([.60,.74,.76],'f4')*(.42+.75*np.clip(y/.30,0,1))[...,None]
    c=c*(1+AXL*sm_((i-271)/5.)*(1-sm_((i-283)/4.)));pr=np.dstack([c*a[...,None],a])
    def at(t):
        """place at time t: on the deck until f280, then one leap towards us; returns matrix, depth, foot, height in pixels"""
        s=float(np.clip((t-280.2)/7.1,0,1));deck=lambda q:(pc.rp.ship(q)@np.r_[AXX+.40*math.sin(.16*(q-260)),AXY,AXD,1])[:3];X=deck(t)
        if t>280.2:
            C=pc.CAM[287];z1=2.6;P1=C[:3,:3]@np.array([(1919-150-960)*z1/F,(540-1180)*z1/F,-z1])+C[:3,3];X=deck(280.2)*(1-s)+P1*s+np.array([0,0,4*.12*s*(1-s)])
        R,o=pose(t);p=R.T@(X-o)
        if p[2]>-.5:return None
        u,w=960+F*p[0]/-p[2],540-F*p[1]/-p[2];k=(2.05-.75*s)*F/-p[2]/hh*(1-(.055*float(sm_((t-264)/12.)) if t<=280 else 0.));rl=math.radians(-16*math.sin(3.1*s));cs,sn=math.cos(rl)*k,math.sin(rl)*k
        return np.array([[-cs,sn,u+cs*cx-sn*foot],[sn,cs,w-sn*cx-cs*foot]]),-p[2],(u,w),hh*k,k,s
    at0=at
    def at(t):
        """the leap as the picture needs it: off the deck after f276, always inside the frame, evenly towards the lens, on the approved place at f287"""
        if t<=276 or os.environ.get('OLDLEAP')=='1':return at0(t)
        A,B,C=at0(275.),at0(276.),at0(287.);xa,xb,xc=A[2][0],B[2][0],C[2][0]
        from scipy.interpolate import PchipInterpolator as PI
        K_=[275,276,277,278,279,280,281,282,283,284,285,286,287,288]
        z=float(PI(K_,[A[1],B[1],21.2,20.0,18.0,15.4,12.4,9.2,5.9,4.75,3.95,3.5,C[1],2.9])(t))
        kh=float(PI(K_,[A[3],B[3],138,146,158,175,198,228,266,314,376,464,C[3],830])(t))
        cy_=float(PI(K_,[A[2][1]-.5*HP(A),B[2][1]-.5*HP(B),62,70,81,95,113,136,166,206,266,372,C[2][1]-.5*HP(C),1000])(t))
        if i>=287:      # the frame before the cut keeps its approved path and blur
            z=float(PI(K_,[A[1],B[1],21.35,20.3,18.8,17.0,15.1,13.2,11.3,9.4,7.5,5.45,C[1],1.6])(t));kh=(2.05-.75*float(np.clip((t-276)/11.,0,1))*.958)*F/z
            cy_=float(PI(K_,[A[2][1]-.5*HP(A),B[2][1]-.5*HP(B),54,59,65,73,83,96,114,141,188,300,C[2][1]-.5*HP(C),1000])(t))
        x=float(PI([275,276,277,278,279,280,281,282,283,284,285,286,287,288],[xa,xb]+[xb+(xc-xb)*q for q in(.085,.17,.255,.34,.425,.51,.59,.67,.745,.84)]+[xc,xc+80])(t))
        s=float(np.clip((t-276)/11.,0,1))*.958;k=kh/hh;w=cy_+.5*kh;rl=math.radians(-16*math.sin(3.1*s));cs,sn=math.cos(rl)*k,math.sin(rl)*k
        return np.array([[-cs,sn,x+cs*cx-sn*foot],[sn,cs,w-sn*cx-cs*foot]]),z,(x,w),kh,k,s
    HP=lambda q:q[3]
    m0=at(i)
    if m0 is None:return None
    pr=cv.GaussianBlur(pr,(0,0),.42/m0[4]) if m0[4]<1 else pr
    sh=pc.shutter(i) if i>=277 else 0.;va,vb=at(i-.25),at(min(i+.25,287.4));sp_=0 if va is None or vb is None else max(np.hypot(*(vb[1+1][k]-va[1+1][k] for k in(0,1))),abs((vb[2][1]-vb[3])-(va[2][1]-va[3])))/max(min(i+.25,287.4)-(i-.25),.1);sh=min(sh,float(np.interp(i,[277,284,285,286,287],[9,11,14,19,26]))/max(sp_,1.));ts=[i] if not sh else [i+sh*(q-.5) for q in np.linspace(0,1,int(min(41,max(7,sh*sp_*1.2))))];acc=0;n=0
    for t in ts:
        q=at(min(t,287.4))
        if q is not None:acc=acc+cv.warpAffine(pr,q[0],(W,H),flags=cv.INTER_CUBIC);n+=1
    global AXF;AXF=dict(foot=m0[2],h=m0[3],s=m0[5],z=m0[1])
    return T(acc/n).permute(2,0,1).clamp(0,4),m0[1],(m0[2][0],m0[2][1]-.5*m0[3])
AXR=float(os.environ.get('AXR','.30'));SKB=os.environ.get('SKB','skinB5');SKG=np.load(E/'skingain_A.npz')['gain'];cv_d=lambda x:TF.max_pool2d(x[None],7,1,3)[0];AXGN=np.load(E/'axgain.npz')['gain'].astype('f4');AXF=None;      # new skin at the brightness of the approved picture, which is also that of f288
AXF=None;AXX,AXY,AXD=(float(q) for q in os.environ.get('AXDECK','3.75,-1.05,-.60').split(','))
AXL=float(os.environ.get('AXL','.28'));SLV=float(os.environ.get('SLV','.62'))
SKB1={263:float(os.environ.get('G263','1.42')),267:float(os.environ.get('G267','1.42'))}
AXV=os.environ.get('AXV','v4')      # v4: same animation and outline as v3, the skin that f288 now wears
AXO=tuple(float(q) for q in os.environ.get('AXO','1180,140' if pc.rp.V3 else '760,360').split(','))
def chk(n,x):
    if not torch.isfinite(x).all():print('NAN',n,int((~torch.isfinite(x)).sum()),torch.nonzero(~torch.isfinite(x))[0].tolist(),flush=True)
def birdfade(i):
    """a wing right on the lens is only a blue sheet: drop it once it has passed behind the scope"""
    v=cv.imread(str(R3/f'POVbirds/measured/{i:04d}.png'),-1);m=v[...,3].astype('f4')/(65535 if v.dtype==np.uint16 else 255);n,l,st,_=cv.connectedComponentsWithStats((cv.dilate(m,np.ones((9,9)))>.03).astype('u1'));w=np.ones((H,W),'f4')
    for k in range(1,n):w[l==k]=np.clip((5200-st[k][4])/1800,0,1)
    return T(w)[None]
def flow(z,i):
    """screen motion of a fixed point at depth z during one shutter, pixels (raw orientation)"""
    a,b=max(i-1,a0),min(i+1,a1-1);A,B,C=pc.CAM[a],pc.CAM[b],pc.CAM[i];y,x=torch.meshgrid(torch.arange(H,device=dev)+.5,torch.arange(W,device=dev)+.5,indexing='ij')
    X=torch.stack([(x-W/2)/F,-(y-H/2)/F,-torch.ones_like(x)],-1)*z[...,None];X=X@T(C[:3,:3]).T+T(C[:3,3]);o=[]
    for M in(A,B):q=(X-T(M[:3,3]))@T(M[:3,:3]);d=(-q[...,2]).clamp(min=.05);o.append(torch.stack([W/2+F*q[...,0]/d,H/2-F*q[...,1]/d]))
    return (o[1]-o[0])/(b-a)*pc.shutter(i)
def streak(c,v,k=.62,lo=2.2):
    """gather along v with a bell weight: the square ends of the box blur melt away and neighbours join into one line"""
    n=v.norm(dim=0,keepdim=True).clamp(min=1e-3);s_=(n*k).clamp(lo,26.);u=v/n;y,x=torch.meshgrid(torch.arange(H,device=dev)+.5,torch.arange(W,device=dev)+.5,indexing='ij');acc=0;sw=0
    for t in np.linspace(-2.1,2.1,23):
        w=math.exp(-.5*t*t);p=torch.stack([(x+u[0]*s_[0]*t)/W*2-1,(y+u[1]*s_[0]*t)/H*2-1],-1)[None];acc=acc+w*TF.grid_sample(c[None],p.float(),mode='bilinear',padding_mode='border',align_corners=False)[0];sw+=w
    return acc/sw
def soft_emit(em,z,i):
    """small specks: thinner and tapered. large blooms and their reflections: keep the place, lose the white square blocks"""
    y=em.amax(0,keepdim=True)[None];k_=9 if shot=='A' else 25;op=TF.max_pool2d(-TF.max_pool2d(-y,k_,1,k_//2),k_,1,k_//2)[0];r=sm((gauss(op[None],3.)[0]/(gauss(y,3.)[0]+2e-4)-.30)/.30);v=flow(z,i)
    wt=sm((gauss(em[None],4.)[0][2:]/(gauss(em[None],4.)[0][1:2]+1e-4)-1.12)/.2)*(y[0]>.02).float();wt=gauss(wt[None],3.)[0].clamp(0,1)      # blue light lying on the water
    big=em*r*(1-wt);sea=em*wt;small=em*(1-r)*(1-wt);sea=gauss(sea[None],1.4)[0]
    return big+streak(small,v,.80,3.)*.80+.75*streak(sea/(1+.9*sea.amax(0,keepdim=True)),v,.45,2.5)
GUNK=float(os.environ.get('GUNK','.58'))
def GRAIN(i,v):          # the very same grain as the third-person cuts
    g=np.random.default_rng(7000+i).normal(0,1,(H,W,1)).astype('f4');return cv.GaussianBlur(g,(0,0),.75)[...,None]*1.9*.75*(.45+.55*np.clip(v.mean(2,keepdims=True)/70,0,1))
LAYERS5='bg bg_light ship hits life_far axolotl smoke muzzle hearts trail hands_gun gun_glow muzzle_bloom life_near leaves_near finish fix'.split()+[];LAYERS5=LAYERS5[:-2]+(['axolotl_lens'] if shot=='B' else [])+LAYERS5[-2:];LAYERS5=[m for n in LAYERS5 for m in ([n,'axolotl_shadow','axolotl_pov'] if n=='muzzle_bloom' and shot=='A' else ['rope',n] if n=='hands_gun' and shot=='A' else [n])];SPL=[None];
from vinefix_fn import fix as VF
TONE=dict(np.load(E/'tone5.npz')) if (E/'tone5.npz').exists() else None
def geo(q,i):
    kx,ky=pc.view_kick(i);M=T([[1.,0,2*kx/W],[0,1.,2*ky/H]])[None];return TF.grid_sample(q[None],TF.affine_grid(M,(1,q.shape[0],H,W),align_corners=False),mode='bicubic',padding_mode='border',align_corners=False)[0].clamp(min=0)
def LOOK(z,i,**kw):
    """everything after the last layer: bloom, recoil of the view, exposure curve, mirror, night haze of tone3. RGB 0..1, no grain"""
    z=z+gauss(z[None].clamp(max=6),16)[0]*.028;z=geo(z,i);z=z*(z+.0030)/(z+.0040)+T([.0005,.0015,.0024])[:,None,None];v=agx(z*EXPO).clamp(0,1).flip(2)
    if TONE is not None:
        k=int(i-a0);h=float(TONE[shot][k]);kk=0. if shot=='A' else float(.6-.4*np.clip((i-262)/22.,0,1)**2*(3-2*np.clip((i-262)/22.,0,1)));x=v**2.2;y=(x*T([.2126,.7152,.0722])[:,None,None]).sum(0,keepdim=True);w=torch.exp(-y/.06)
        if kk:c=sm(((x[2:]-x[:1]*1.05)/(x[:1]+.004)/.35))*kk;x=x*(1+c*T([-.10,.09,-.10])[:,None,None])
        v=(x+h*T([.22,.62,1.])[:,None,None]*w*(1-x)).clamp(0,1)**(1/2.2)
    return v
AXC=[float(q) for q in os.environ.get('AXC','1.27,1.09,.90').split(',')]      # skin back towards the mint of the third-person frames (hue 150), a little of the moon's blue left
AXDIR=os.environ.get('AXDIR','Leap/v4r_povA2/out')
_RP={}
_RG={}
def rope_at(i):
    """comparison cut: the rope is rendered on every fourth frame, between them the rigid rope is carried along its measured centre line"""
    from scipy.interpolate import CubicSpline as CS
    if not _RP:
        for f in sorted((E/'platesMR').glob('hands_????.npz')):
            q=np.load(f)['rgba'].astype('f4');x=np.arange(W);_RP[int(f.stem[-4:])]=[q]+[float((q[y-6:y+6,:760,3].sum(0)*x[:760]).sum()/q[y-6:y+6,:760,3].sum()) for y in(40,560)]
    K=sorted(_RP);j=max(k for k in K if k<=i);n=min(k for k in K if k>=i);t0,t1=(float(CS(K,[_RP[k][c] for k in K])(i)) for c in(1,2));o=0
    for k,w in((j,1-(i-j)/max(n-j,1)),(n,(i-j)/max(n-j,1))):
        if w<=0:continue
        q,b0,b1=_RP[k];sh=((t1-t0)-(b1-b0))/520.;o=o+w*cv.warpAffine(q,np.array([[1,sh,t0-b0-sh*40],[0,1,0]]),(W,H),flags=cv.INTER_CUBIC).clip(0)
    if not _RG:      # leaf shade slides over the rope within one or two frames and reads as flicker: keep the shade, ease its change over time
        m={k:float(v[0][20:380][...,1][v[0][20:380][...,3]>.97].mean()) for k,v in _RP.items()};L=np.log([m[k] for k in K])
        for k in K:w=np.exp(-.5*((np.array(K)-k)/2.2)**2);_RG[k]=float(np.exp((L*w).sum()/w.sum())/m[k])
    if i in _RG:o=np.concatenate([o[...,:3]*_RG[i],o[...,3:]],-1)
    return T(o).permute(2,0,1).clamp(0,40)
def pov_axo(i):
    if shot!='A' or not 77<=i<=95:return None
    rd=lambda n,c:T(cv.imread(str(R3/f'{AXDIR}/{n}/{i:04d}.png'),-1).astype('f4')[...,c].copy()/65535).permute(2,0,1).flip(2)
    q=geo(rd('rgba',[2,1,0,3]),i).flip(2).clamp(0,1);sh=1-geo(1-rd('shadow',[2,1,0]),i).flip(2).clamp(0,1);a=q[3:];c=q[:3]/a.clamp(min=1e-3);w=sm((c[2:]/c[1:2].clamp(min=.02)-.86)/.16)*sm((c[1:2]/c[:1].clamp(min=.02)-1.15)/.35);c=c*(1+w*(T(AXC)[:,None,None]-1));return torch.minimum(c.clamp(0,1)*a,a),a,sh
ROPEK=float(os.environ.get('ROPEK','.62'))
LK=dict(s0=1.70,c0=(1000.,380.),k={259:(868.,262.,1.),260:(395.,520.,1.06),261:(-330.,1010.,1.13),262:(-1010.,1560.,1.20),263:(-1700.,2100.,1.26)})
def lens(i):
    """f258's finished face (its outline is still inside the picture), scaled evenly to the size of f259 and carried on along one arc: off the lens, down to the left"""
    if not 260<=i<=262:return None
    q=cv.imread(str(R3/'AE/third/v4_layers/axolotl_lens/100/0258.png'),-1).astype('f4')/65535;xx=np.arange(W)[None];yy=np.arange(H)[:,None];f=np.clip((W-1-xx)/230.,0,1);f=f*f*(3-2*f);q=q*f[...,None]      # its gills ran out of that picture on the right: let them end softly
    from scipy.interpolate import PchipInterpolator as PI
    K=sorted(LK['k']);P=[PI(K,[LK['k'][k][c] for k in K]) for c in range(3)];acc=0;ts=np.linspace(i-.17,i+.17,21) if i<262.9 else [i]
    for t in ts:
        x,y,k=(float(p(max(259,t))) for p in P);k*=LK['s0'];acc=acc+cv.warpAffine(q,np.array([[k,0,x-k*LK['c0'][0]],[0,k,y-k*LK['c0'][1]]]),(W,H),flags=cv.INTER_LINEAR)
    acc=cv.GaussianBlur(acc/len(ts),(0,0),4.);g=np.load(E/'lensgain.npy') if (E/'lensgain.npy').exists() else np.ones(3,'f4');acc[...,:3]*=g;acc=np.clip(acc,0,1);acc[...,:3]=np.minimum(acc[...,:3],acc[...,3:]);return T(acc[...,[2,1,0,3]].copy()).permute(2,0,1)
def SP_new(i):
    SPL[0]=None
    if os.environ.get('SPLIT')=='1':
        sys.path.insert(0,'E:/GreenScreen_3D/AE/aep_v4');from split_v4 import Split
        SPL[0]=Split(i,E/os.environ.get('LAYOUT','match1_layers')/shot,lambda z,**k:LOOK(z,i),layers=LAYERS5,objects={'ship','axolotl','axolotl_lens','axolotl_pov','axolotl_shadow','rope','hearts','hands_gun'});SPL.append(i)
def SP_put(n,z,a=None):
    if SPL[0] is not None:SPL[0].put(n,z,None if a is None else geo(a.clamp(0,1),SPL[-1]).clamp(0,1).flip(2))
def frame(i,L,save=False):
    sh=pc.shutter(i);K=max(6,min(20,int(pc._speed(i)*sh/2.2)+4));acc=None;w2=float(np.clip((i-REF[0])/(REF[1]-REF[0]),0,1));w2=w2*w2*(3-2*w2)
    K=1 if BGD else K;falls=Plate('falls',i,blur=False) if not BGD and (P/f'{shot}_falls_{i:04d}.npz').exists() else None
    if falls:falls.t=disc(falls.t.float(),coc(15)*.75).half()
    ship=torch.zeros(4,H,W,device=dev);birds=png('POVbirds/measured',i)*(birdfade(i) if shot=='A' else 0)
    lamps=[(MZ[i][0]+MZ[i][1]*.15,T([1.,.05,.24])*(.55*[1.,.18,.74,.56,.14][i%5] if (i<100 or i<274) else 0))]
    j=int((i-life['times'][0])*2)
    for k,b in enumerate(life['hb'][:NM]):
        if life['hZ'][k][j]>0 and i-b<4:lamps.append((life['hM'][k][j][:3,3],T(life['hC'][k])*.55))
    for n in range(K):
        t=i+sh*((n+.5)/K-.5);R,o=pose(t);D=rays(R,o);oT=T(o);Df=rays(R,o,1) if False else None
        if L is not None:X0,g0,t0=L['rock'][0].hit(oT,D)
        z=torch.zeros(3,H//2,W//2,device=dev)
        def lay(name,dst,rk=None):
            if L is None:return dst
            res=0;tw=0
            for q,wt in zip(L[name] if name!='falls' else [falls],(1-w2,w2) if name!='falls' else (1,)):
                if wt<.004:continue
                X,g,tt=q.hit(oT,D)
                if name in AMP:g=g+sway(name,g,X,t)
                c=TF.grid_sample(q.t.float(),up(g.permute(2,0,1)[None])[0].permute(1,2,0)[None],mode='bilinear',padding_mode='zeros',align_corners=False)[0];
                if name=='falls':
                    nz=TF.grid_sample(SL[0],torch.stack([g[...,0]*.55+.004*t,g[...,1]*.5+.011*t],-1)[None],padding_mode='reflection',align_corners=False)[0,0]+.6*TF.grid_sample(SL[2],torch.stack([g[...,0]*.9-.006*t,g[...,1]*.8+.017*t],-1)[None],padding_mode='reflection',align_corners=False)[0,0]
                    c=c*up(sm((.86-g[...,1]+.9*nz)/.75)[None,None])[0];spray=sm((g[...,1]-.18+.8*nz)/.7)*sm((2.0-g[...,1]+1.0*nz)/1.2)*sm((1.25-g[...,0].abs())/.45)*(.62+.9*nz).clamp(0,1)
                res=res+wt*c;tw=tw+wt;Xs,ts=X,tt
            c=res/tw;a=c[3:]*1.;rgb=c[:3]*T(GAIN[name])[:,None,None]
            if name in('rock','vegN','vegF','canopy'):
                y=rgb.mean(0,keepdim=True);rgb=(rgb*.72+y*T([.80,1.02,1.18])[:,None,None]*.28);rgb=rgb*(1-.45*sm(y/.10))        # calmer highlights, one hue family
                lit=0
                for p,cc in lamps:q_=(Xs-T(p)).square().sum(-1,keepdim=True);lit=lit+.30*cc[None,None]/(q_+.25)*torch.exp(-q_/.8)
                rgb=rgb+up(lit.permute(2,0,1)[None])[0]*(y*3.2+.004*a)
            if name=='glow':
                ph=TF.grid_sample(PH['glow'][1],g[None],padding_mode='border',align_corners=False)[0,0]*9;rgb=rgb*up((.72+.5*torch.sin(.115*t+ph)+.16*torch.sin(.27*t+2*ph))[None,None].clamp(min=.12))[0]
            tu=up(ts[None,None])[0];
            if name not in('rock',):
                vis=sm((up(t0[None,None])[0]+.55-tu)/.5);rgb=rgb*vis;a=a*vis
            f=(1-torch.exp(-((tu-2.4).clamp(min=0)/({'falls':48.,'rock':FOGR}.get(name,13.)))));fc=up(fogcol(Xs,oT).permute(2,0,1)[None])[0]
            if name=='glow':return dst*(1-a*.8)+rgb*(1-f*.8)
            if name=='falls':
                m=up(gauss(spray[None,None],3))[0]*.62;return (dst*(1-a)+rgb*(1-f)+fc*f*a)*(1-m)+m*(fc*1.15+T([.010,.030,.050])[:,None,None])
            return dst*(1-a)+rgb*(1-f)+fc*f*a
        def bank(dst,dist,k,dens):
            a,c=slab(D,o,dist,t,k,dens);a=up(a[None])[0];return dst*(1-a)+up(c[None])[0]*a
        b=up((fogcol(oT+D*14,oT).permute(2,0,1)*1.)[None])[0];b=lay('rock',b)
        if falls:b=lay('falls',b)
        b=bank(b,13.,0,.42);b=lay('vegF',b)
        if n==0 or True:b=b*(1-ship[3:])+ship[:3]*.62+ship[3:]*.0
        acc=b if acc is None else acc+b
    bg=acc/K;ub,uz=ext(f'{shot}_bg',i)
    em0=em1=None
    if ub is not None and pc.rp.V3:
        em0,_=ext(f'{shot}_emit',i)
        if em0 is not None:
            em0=torch.minimum(em0[:3],ub[:3]);soft_=Path(BGD+'_newcam',f'{shot}_emit_{i:04d}.npz').exists();em1=em0 if soft_ else soft_emit(em0,torch.where(uz>0,uz,torch.full_like(uz,60.)).clamp(.3,60),i);rest=ub[:3]-em0      # soft_: the plate itself has the soft shutter
            if shot=='B' and not soft_:      # wet glints on leaves: same square ends, same cure. warm lit vines stay
                yr=rest.mean(0,keepdim=True)[None];op=TF.max_pool2d(-TF.max_pool2d(-yr,15,1,7),15,1,7)[0];gw=sm((yr[0]-.05)/.10)*sm((yr[0]/(op+.012)-1.6)/1.0)*sm((rest[2:]*1.12-rest[:1])/(yr[0]*.12+1e-3));gw=TF.max_pool2d(gw[None],3,1,1)[0];gl_=rest*gw;fl_=torch.minimum(gl_,op*1.3);gl_=gl_-fl_
                rest=rest-gl_+.8*streak(gl_,flow(torch.where(uz>0,uz,torch.full_like(uz,60.)).clamp(.3,60),i),.80,2.5)
            ub=torch.cat([rest+em1,ub[3:]])
    if ub is not None:bg=ub[:3]*BGE;f_=1-torch.exp(-((uz.clamp(max=60)-3.).clamp(min=0)/float(os.environ.get('BGFOG','60'))));bg=bg*(1-f_)
    if ub is not None and shot=='B' and LIFE3 and i>=277:      # moon glitter on the pool right under the wrist: one wide pale patch -> dim blue sparkle
        yy_=torch.arange(H,device=dev).float()[:,None];xx_=W-1-torch.arange(W,device=dev).float()[None];g_=sm((1060-xx_)/160)*sm((yy_-690)/70)*sm(torch.tensor((i-276)/3.));y_=bg.mean(0);u_=y_/(y_+.05);t_=y_/(1+13.*y_);w_=g_[None];c_=bg*(1-u_)[None]+y_[None]*T([.42,1.02,1.58])[:,None,None]*u_[None];bg=bg*(1-w_)+w_*c_*(t_/(y_+1e-5))[None]
    if ub is not None and pc.rp.V3 and shot=='B' and os.environ.get('NIGHT','1')=='1':y=(bg[1:].mean(0,keepdim=True)*.8+bg.amin(0,keepdim=True)*.2);y=y/(1+NK*y);bg=y*T([.20,.92,1.22])[:,None,None]*.72+torch.stack([torch.minimum(bg[0],bg[1]*.8),bg[1],bg[2]])/(1+NK*bg.mean(0,keepdim=True))*.28
    chk('acc',bg);R,o=pose(i);D=rays(R,o);oT=T(o);bg=bank2(bg,D,o,8.8,i,1,.24*BGAIR);bg=bg+up(gauss(shafts(D,o,i)[None,None],5))[0]*T([.010,.050,.088])[:,None,None]*SHAFT
    bg=air(bg,'hazeF',i)
    bf,bc,blam=bursts(i,sh);SP_new(i);SP_put('bg',bg)
    R0_[0]=R
    if ub is not None:                               # leaves and trunks take the light of shots and hits by distance; glowing plants wake along the heart's path
        zb=gauss(fill(uz[None,None].clamp(max=60),(uz<200).float()[None,None]),1.5)[0,0];Xb=oT+D_C(D)*zb[...,None];bl=0
        for p_,c_ in lamps:q_=(Xb-T(p_)).square().sum(-1);bl=bl+c_[:,None,None]*.9/(q_+.5)*torch.exp(-q_/14.)
        if torch.is_tensor(bl):bl=bl/(1+bl.amax(0,keepdim=True)/.25)      # a trunk next to the muzzle is tinted, not painted
        for p_,c_ in blam:q_=(Xb-T(p_)).square().sum(-1);bl=bl+T(c_)[:,None,None]*HITB/(q_+2.)*torch.exp(-q_/HITR)
        yb=bg.mean(0,keepdim=True);bg=bg+(yb*1.2+bg*.8+.0015)*bl;em=em1 if em1 is not None else ext(f'{shot}_emit',i)[0]
        if em is not None:
            wk=0
            for b in shots:
                if not 0<=i-b<14:continue
                mu_,u_=T(TR[b][:3]),T(TR[b][3:6]);V_=Xb-mu_;l_=(V_*u_).sum(-1);d_=(V_-u_*l_[...,None]).norm(dim=-1);t_=i-b+.5-l_.clamp(min=0)/max(TR[b][7],.5)-d_*.9;wk=wk+torch.exp(-d_/2.2)*(l_>-.6)*(t_>0)*(1-torch.exp(-t_.clamp(min=0)/.5))*torch.exp(-t_.clamp(min=0)/4.)
            if not isinstance(wk,int):bg=bg+em[:3]*(2.6*wk.clamp(max=1.4))[None]*T([1.25,.92,1.05])[:,None,None]
    ship_z=None
    ubz=None if ub is None or uz.amin()>=uz.amax()-1e-3 else torch.where(uz>0,uz,torch.full_like(uz,1e3)).clamp(max=200)
    def hold_bg(zq,soft):
        if ubz is None:return 1.
        zq_=zq if torch.is_tensor(zq) else torch.full((H,W),float(zq),device=dev);return gauss(sm((ubz-zq_+soft)/soft)[None,None],.9)[0]
    SP_put('bg_light',bg);lay_bg=bg.clone();ra,rz=npz(f'{shot}_raid',i)
    if ra is not None:
        rz=fill(rz[None,None].clamp(max=40),((ra[3]>.3)&(rz<90)).float()[None,None])[0,0];f=1-torch.exp(-((rz-3.).clamp(min=0)/RAIDL));fc=up((fogcol(oT+D*14,oT)).permute(2,0,1)[None])[0]*1.15+T([.006,.018,.030])[:,None,None]
        c=ra[:3];y=c.mean(0,keepdim=True);c=c*T([1.02,.96,.94])[:,None,None]*RAIDG;m_=c.amax(0,keepdim=True);c=c/(1+.35*m_+.55*(m_-.35).clamp(min=0));m_=c.amax(0,keepdim=True);gd_=sm((c[1:2]/(torch.maximum(c[:1],c[2:])+.004)-1.5)/.8);n_=torch.where(m_>.05,.05+.13*(1-torch.exp(-(m_-.05)/.42)),m_);c=c*(1+gd_*(n_/m_.clamp(min=1e-5)-1));c=c+ra[3:]*T([.0045,.0085,.0125])[:,None,None]*torch.exp(-m_/.02);q=torch.cat([c*(1-f)+fc*f*ra[3:],ra[3:]]);gp_=None
        if os.environ.get('LIFE3')=='1' and (shot=='B' or i>=93):
            import pieces as PCS
            nb=[npz(f'{shot}_raid',j)[0] for j in(i-1,i+1)];nb=[ra if v is None else v for v in nb];q,gp_=PCS.shade(q,ra,*nb)
        if shot=='B' and i>=270:q=ember(q,ra,i)
        q=disc(q[None],1.4)[0];q=q*hold_bg(rz.clamp(max=float(os.environ.get('SETZ','8.5'))),.8);bg=over(bg,q)+gauss(q[None,:3].clamp(max=1.5),30)[0]*.10;lay_raid=q;ship_a=q[3:]
        if gp_ is not None:bg=bg+gp_
    if ra is not None:ship_z=torch.where(ra[3]>.3,rz,torch.full_like(rz,1e3));SP_put('ship',bg,ship_a)
    if bf is not None:bg=over(bg,bc)+bf*.9+gauss(bf[None],9)[0]*.26+gauss(bf[None],70)[0]*.20;SP_put('hits',bg)
    pa,pz=ext(f'{shot}_mid',i)
    if pa is None and ub is None:pa,pz=npz(f'{shot}_mid',i)      # a new background brings its own trees
    Dc=up((D/(-(D@T(R))[...,2:])).permute(2,0,1)[None])[0].permute(1,2,0)
    if pa is not None:
        az=fill(pz[None,None].clamp(max=9),(pa[None,3:]>.5).float()*(pz<8.9).float());az=gauss(az,2.)[0,0];X=oT+Dc*az[...,None]
        c=pa[:3]*T([.46,.62,.66])[:,None,None];y=c.mean(0,keepdim=True);c=c*.8+y*T([.62,1.05,1.20])[:,None,None]*.2;c=c*(.95+.25*sm(y/.06))*(1-.35*sm((y-.05)/.12))+pa[3:]*fogcol(X,oT).permute(2,0,1)*.10;Nm=normal(X,2.);lit=0
        for p,cc in lamps:q=(X-T(p)).square().sum(-1,keepdim=True);lit=lit+.16*cc[None,None]/(q+.10)*torch.exp(-q/.22)*facing(Nm,T(p)-X,.10)
        for p,cc in blam:L_=T(p)-X;q=L_.square().sum(-1,keepdim=True);lit=lit+T(cc)[None,None]*.30/(q+1.2)*torch.exp(-q/16.)*facing(Nm,L_,.35)
        c=c+lit.permute(2,0,1)*(y*3.0+.003*pa[3:]);f=1-torch.exp(-((az-1.5).clamp(min=0)/MIDL))
        mid=torch.cat([c*(1-f)+fogcol(X,oT).permute(2,0,1)*f*pa[3:],pa[3:]]);bg=over(bg,mid);near_a=pa[3]*sm((4.6-az)/1.)
    else:mid=None;near_a=torch.zeros(H,W,device=dev)
    ba,bz=npz(f'{shot}_bloom',i) if ub is None else (None,None)
    if ba is not None:
        bz=gauss(fill(bz[None,None].clamp(max=20),((ba[3]>.05)&(bz<60)).float()[None,None]),2.)[0,0];f=1-torch.exp(-((bz.clamp(max=14)-2.2).clamp(min=0)/8.));hide=1. if mid is None else 1-pa[3:]*sm((bz-az-.5)/.6)
        br=gauss(noise_at(X if mid is not None else oT+Dc*6.,i)[None],6.)[0];bs=gauss(ba[None,:3].clamp(max=2.5),3.4)[0];bs=bs/(1+1.6*bs.amax(0,keepdim=True));c=bs*T([.30,.62,.60])[:,None,None]*br*hide*(1-.6*f)*.42;bg=bg*(1-gauss(ba[None,3:],3.4)[0]*hide*.6)+c;bg=bg+gauss(c[None],22)[0]*.10
    bg=bank2(bg,D,o,4.0,i,2,.10*BGAIR,1-near_a)
    lay_out={'bg':bg}
    lay_out['bg']=lay_bg
    if ra is not None:lay_out['raid']=lay_raid;lay_out['z_raid']=rz
    if bf is not None:lay_out['burst'],lay_out['burst_dust']=bf,bc
    def behind(q,zq):
        """hold a flying element out behind whatever plant or trunk is nearer than it"""
        if mid is None:
            if ubz is None:return q
            zz=fill(torch.nan_to_num(zq,posinf=900.)[None,None].clamp(max=60),(q[3:]>.02).float()[None]*(zq<100).float())[0,0];return q*hold_bg(zz,.4)
        m=(q[3:]>.02).float();zz=fill(zq[None,None].clamp(max=40),m[None]*(zq<100).float())[0,0];return q*(1-pa[3:]*sm((zz-az-.15)/.35))
    chk('bg',bg);AIRH[:]=[behind];z=life2(bg,'behind',i,behind) if LIFE2 else air(air(bg,'hazeM',i),'dustF',i)
    fa,fz=npz(f'{shot}_flyF',i) if not LIFE2 else (None,None)
    if fa is not None:
        fa=calm(behind(fa,fz))
        fz=fill(fz[None,None].clamp(max=20),((fa[3]>.02)&(fz<100)).float()[None,None])[0,0];f=1-torch.exp(-((fz.clamp(max=20)-2.)/9.).clamp(min=0));c=torch.cat([fa[:3]*1.05*(1-.6*f),fa[3:]*(1-.25*f)]);lay_out['fly']=c;z=over(z,c)
    ax=None if shot=='B' else axolotl(i)
    SP_put('life_far',z)
    if ax is not None:
        q=ax[0];zx=ax[1]
        if shot=='B' and pc.rp.V3:
            f_=1-math.exp(-max(0,zx-3.)/RAIDL);fc_=up((fogcol(oT+D*14,oT)).permute(2,0,1)[None])[0]*1.15+T([.006,.018,.030])[:,None,None];q=torch.cat([q[:3]*(1-f_)+fc_*f_*q[3:],q[3:]])
            if zx>4:q=disc(q[None],1.4*min(1,(zx-4)/5))[0]                # same softness as the ship
            top_,hp0=AXF['foot'][1]-AXF['h'],AXF['h'];zp_=zx+(1.5 if zx<14 and i<287 else 0.)*((torch.arange(H,device=dev).float()[:,None]-top_)/hp0*2-1).clamp(-1,1).expand(H,W);hf=hold_bg(zp_.clamp(max=float(os.environ.get('SETZ','8.5'))),.8);hf=hf if hf.dim()==3 else hf[None];wm_=sm((z[:1]-z[2:3]*1.1-.006)/.03);hf=torch.maximum(hf,gauss((TF.max_pool2d(hf[None],7,1,3)[0]*wm_)[None],.5)[0]).clamp(0,1)      # vines keep their width; only the warm window light that leaked beside them is covered by the body
            hs=1.
            if ship_z is not None and zx>9:hs=1-ship_a[0]*gauss(sm((zx-ship_z-AXR)/.12)[None,None],.6)[0,0]
            q=q*hf*hs;k_=max(0.,1-(i-276)/2.) if i>276 else 1.
            if k_>0 and ship_z is not None:                 # contact and soft shade on the planks
                (fx,fy),hp=AXF['foot'],AXF['h'];yy_,xx_=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij')
                e1=torch.exp(-(((xx_-fx)/(.17*hp))**2+((yy_-fy+.01*hp)/(.035*hp))**2));e2=torch.exp(-(((xx_-fx)/(.34*hp))**2+((yy_-fy)/(.10*hp))**2));z=z*(1-(.55*e1+.28*e2).clamp(0,.75)*ship_a*hf*k_)
        else:q=behind(q,torch.where(q[3]>.02,torch.full((H,W),zx,device=dev),torch.full((H,W),1e3,device=dev)))
        if shot=='B' and pc.rp.V3:kd_=.34*sm_((i-272)/5.)*(1-sm_((i-284)/3.));z=z*(1-kd_*(gauss(q[None,3:],15)[0]*1.3).clamp(0,1)) if kd_>0 else z      # a little depth between the animal and the ship behind it
        z=over(z,q)+gauss(q[None,:3],26)[0]*.35;lay_out['axolotl']=q;axa_=q[3:]
        print('AXO',i,'depth %.1f'%zx,'alpha px',int((q[3]>.3).sum()),'of',int((ax[0][3]>.3).sum()),flush=True)
    else:axa_=None
    if axa_ is not None:SP_put('axolotl',z,axa_)
    birds[:3]*=.8;z=over(z,birds);sp=spores(i,sh)*(0. if LIFE2 else 1.);z=z+sp;lay_out['spores']=sp
    fl,smk=muzzle(i,sh);z=z*(1-smk)+smk*T([.070,.125,.165])[:,None,None]*(.75+2.2*up(shafts(D,o,i)[None,None])[0])*(1+1.2*gauss(fl[None],30)[0])
    chk('mid',z);tr,_t=tracer(i,sh);chk('tr',tr);chk('fl',fl);SP_put('smoke',z);z=z+fl+tr*.55;SP_put('muzzle',z)
    ha,hz=npz(f'{shot}_hearts',i)
    if ha is not None:
        ha=hdown(behind(ha,hz),i);ha=torch.cat([ha[:3]*1.25,ha[3:]])
        gl=gauss(ha[None,:3],7)[0]*.10+gauss(ha[None,:3],34)[0]*.12;z=over(z,ha)+gl+tr*.45*(1-gauss(ha[None,3:],2.)[0]);lay_out['hearts']=ha;lay_out['heartglow']=gl;SP_put('hearts',z,ha[3:])
    tsm=_t;z=z*(1-tsm)+tsm*(T([.075,.125,.165])[:,None,None]+.9*gauss((tr+fl)[None],14)[0]);z=z+gauss(tr[None],9)[0]*.30;lay_out['tracer']=tr;lay_out['flash']=fl
    SP_put('trail',z)
    if not LIFE2:z=air(air(z,'hazeN',i),'dustN',i)
    rp_=rope_at(i) if shot=='A' else None
    if rp_ is not None and os.environ.get('ROPE')!='0':
        ra=rp_[3:].clamp(0,1);rc=rp_[:3].clamp(min=0)*ROPEK;ry=(rc*T([.25,.55,.20])[:,None,None]).sum(0,keepdim=True);rc=rc*.45+ry*T([.92,1.,1.12])[:,None,None]*.55;lp=gauss(torch.cat([rc,ra])[None],9)[0];lm=lp[:3]/lp[3:].clamp(min=.02);rc=rc/ra.clamp(min=.02);ly=(lm*T([.25,.55,.20])[:,None,None]).sum(0,keepdim=True);d_=rc-lm;rc=(lm+torch.where(d_>0,ly*.9*torch.tanh(d_/(ly*.9+1e-4))*.55,d_*.8)).clamp(min=0)*ra;rc=rc+ra*gauss(fl[None].clamp(max=4),90)[0]*.10;q=gauss(torch.cat([rc,ra])[None],float(os.environ.get('ROPEB','2.6')))[0];z=over(z,q);SP_put('rope',z,q[3:])
    hn,hzz=npz('hands',i);a_f=min([i-b for b in shots if b<=i] or [9]);hlamps=[(MZ0[i][0]+MZ0[i][1]*.05+np.array([0,0,.03]),T([1.,.10,.36]),{0:.30,1:.05}.get(a_f,0.),.10),(MZ0[i][0]+MZ0[i][1]*.16+np.array([0,0,.02]),T([1.,.12,.40]),{0:1.,1:.18}.get(a_f,0.),9.)]+[(life['hM'][k][j][:3,3],T(life['hC'][k]),(1.2 if i==b else .25),.10) for k,b in enumerate(life['hb'][:NM]) if life['hZ'][k][j]>0 and 0<=i-b<3]
    assert hn is not None or os.environ.get('TEST')=='1',('hands missing',i)      # a cut can never contain a frame without hands and gun
    if hn is not None:
        if shot=='B' and pc.rp.V3:              # the last finger tips of the rope hand in the corner
            kp=1-sm((330-torch.arange(W,device=dev).float())/40.)[None,None]*sm((470-torch.arange(H,device=dev).float())/40.)[None,:,None];hn=hn*kp
        hc=hn[:3].clamp(min=0)*T([.80,.80,.82])[:,None,None];ha_=hn[3:].clamp(min=1e-3);hg=1.;hc=hc*(1+(hg-1)*sm((760-torch.arange(W,device=dev))/160.)[None,None])
        solid=((hn[3]>.6)&(hzz<3.)).float()[None,None];zh=fill(hzz[None,None].clamp(max=3),solid);Xh=oT+Dc*zh[0,0][...,None];w_=gauss(solid,5.).clamp(min=.02);zs=gauss(zh*solid,5.)/w_;zs=zs*(w_>.05)+zh*(w_<=.05);XN=oT+Dc*zs[0,0][...,None];mu,ax=T(MZ0[i][0]),T(MZ0[i][1]);s_=((mu-XN)*ax).sum(-1);rr=((XN-mu)+ax*s_[...,None]).norm(dim=-1)
        gun=sm((.095-rr)/.03)*sm((.46-s_)/.06);y=hc.amin(0,keepdim=True)*.7+hc.mean(0,keepdim=True)*.3;hc=hc*(1-gun)+(y*T([.86,1.,1.16])[:,None,None]*(1-.25*sm(y/.3))+(hc-hc.mean(0,keepdim=True))*.25).clamp(min=0)*gun     # baked pink taken off the metal, the light below is put back by distance
        # pink that was baked into the render: only what exceeds the green channel in both red and blue, so brown skin and steel stay
        ex=(torch.minimum(hc[0],hc[2])-hc[1]*1.03).clamp(min=0);hc=torch.stack([hc[0]-ex,hc[1]+ex*.15,hc[2]-ex*.9]).clamp(min=0)
        if shot=='B' and pc.rp.V3 and os.environ.get('SKINT')=='1':      # only for the first, waxy hand
            yy0=torch.arange(H,device=dev).float()[:,None];rb=gauss((hc[0]/(hc[2]+.0012))[None,None].clamp(max=3)*ha_[None],2.5)[0,0];sk=sm((s_-.425)/.03)*sm((.640-s_)/.03)*sm((rr-.045)/.015)*sm((.150-rr)/.03)*sm((rb-.80)/.14)*sm((yy0-560.)/40);sk=gauss(sk[None,None],2.)[0];y=hc.mean(0,keepdim=True);y=y/(1+3.5*y);hc=hc*(1-sk)+y*T([1.62,.80,.50])[:,None,None]*sk
        if LIFE3:
            import skinmask as SKM
            while not (E/f'{SKB}/skin_{i:04d}.npz').exists() or time.time()-(E/f'{SKB}/skin_{i:04d}.npz').stat().st_mtime<3:time.sleep(1)
            k_=T(np.load(E/f'{SKB}/skin_{i:04d}.npz')['skin'].astype('f4'))[None].clamp(0,1);a_=torch.cat([hc,hn[3:]]).permute(1,2,0).cpu().numpy();b_,ht=SKM.poke(a_,k_[0].cpu().numpy())
            if i==80 and shot=='A':          # one frame of bare skin in a gap of the cuff
                q_=np.zeros((H,W),'u1');cv.fillPoly(q_,[np.array([(462,955),(488,960),(512,1003),(533,1040),(538,1062),(520,1075),(478,1075),(462,1030)]),np.array([(405,1030),(448,1030),(448,1080),(405,1080)])],1);q_=T(q_[:,::-1].copy().astype('f4'))[None];src=((k_[0]<.05)&(hn[3]>.9)&(q_[0]<.5)&(hc.amax(0)/(hc.amin(0)+1e-4)<2.2)).float()[None,None];mm=gauss(cv_d(q_*(k_>.03).float())[None],1.2)[0].clamp(0,1);fc=fill(hc[None],src)[0];hc=hc*(1-mm)+fc*mm*.72;k_=k_*(1-mm);a_=torch.cat([hc,hn[3:]]).permute(1,2,0).cpu().numpy();b_,ht=SKM.poke(a_,k_[0].cpu().numpy())
            if ht:print('poke',i,ht,flush=True);hc=T(b_).permute(2,0,1)[:3];k_=k_*(1-T(SKM.LAST[0])[None])
            if shot=='B' and i in SKB1:      # an unseen leaf cuts the warm beam for a single frame: half of that dip is given back, by broad areas so that grain, glints and finger contacts stay
                k1_=(k_/ha_).clamp(0,1);y1_=hc.mean(0,keepdim=True)/ha_;w1_=gauss(k1_[None],22.)[0].clamp(min=.02);l1_=gauss((y1_*k1_)[None],22.)[0]/w1_;m1_=(l1_*k1_).sum()/k1_.sum().clamp(min=1);hc=hc*(1+k1_*(SKB1[i]-1)*(m1_/l1_.clamp(min=1e-4)).clamp(.6,1.5))
            if i==270:k_=k_.clone();k_[:,990:1070,W-400:W-345]=0      # stray skin speck on the sleeve
            y=hc.mean(0,keepdim=True)*(1. if shot=='B' else SKG[i-72]);yy=y/(1+(1.6 if shot=='B' else .9)*y)*(.80 if shot=='B' else 1.12);k_=(k_/ha_).clamp(0,1)*(1. if shot=='A' else 1-sm((((mu-Xh)*ax).sum(-1)-.622)/.010)[None]);co_=1-sm((gauss((hc[0]/(hc[2]+1e-4))[None,None].clamp(max=4),1.6)[0]-1.05)/.7)
            if shot=='B':co_=co_.clamp(min=.86)
            if shot=='A':co_=co_*.07+.74;hc=hc*(1-k_)+k_*hc*SKG[i-72]      # the light swings from amber to blue along this shot: skin keeps one hue, a fifth of the coloured light stays on it
            hc=hc*(1-k_)+k_*(co_*yy*T([1.03,.78,.66] if shot=='B' else [1.06,.77,.64])[:,None,None]+(1-co_)*hc)      # moonlit skin: brown stays brown, no waxy highlights
            if os.environ.get('SKDBG'):cv.imwrite(f'skdbg_{i}.png',(k_[0].cpu().numpy()*255).astype('u1'))
        if True:          # blackened steel and navy cloth as on the photographed rifle and jacket: less sky blue, deeper body, the edges keep their glint; brown skin stays
            skf_=E/f'{SKB}/skin_{i:04d}.npz';skm_=(T(np.load(skf_)['skin'].astype('f4'))[None].clamp(0,1)/ha_).clamp(0,1)*(1. if shot=='A' else 1-sm((((mu-Xh)*ax).sum(-1)-.622)/.010)[None]) if skf_.exists() else None
            if i==270:skm_=skm_.clone();skm_[:,990:1070,W-400:W-345]=0
            wr_=skm_ if skm_ is not None else sm((gauss((hc[0]/(hc[2]+.001))[None,None].clamp(max=4),2.5)[0]-1.05)/.45)*sm((s_-.36)/.04)[None];y=(hc*T([.25,.55,.20])[:,None,None]).sum(0,keepdim=True);n_=hc*.55+y*T([.93,1.0,1.10])[:,None,None]*.45;u_=y/ha_;n_=n_*(GUNK+(1-GUNK)*sm((u_-.10)/.35));hc=hc*wr_+n_*(1-wr_)
            if shot=='B' and skm_ is not None:s2_=((mu-Xh)*ax).sum(-1);r2_=((Xh-mu)+ax*s2_[...,None]).norm(dim=-1);sl_=(sm((r2_-.052-.012*(s2_<.6))/.008)*sm((s2_-.525)/.02))[None]*(1-skm_);sl_=gauss(TF.max_pool2d(sl_[None],3,1,1),.7)[0]*(1-skm_);ys_=hc.mean(0,keepdim=True);hc=hc*(1-sl_)+sl_*SLV*(ys_/(1+3.*ys_/ha_))*T([.88,.96,1.16])[:,None,None]      # torn navy sleeve and its loose threads
        cr=((hc[0]-hc[2])/(hc.amax(0)+.002));metal=(1-sm(gauss(cr[None,None]*hn[3:][None],6.)[0,0]/.28))[...,None]
        tip=sm((.115-s_)/.02)*sm((s_+.05)/.02)*sm((.06-rr)/.02);y=hc.mean(0,keepdim=True)/ha_;m0=(y*tip).sum()/tip.sum().clamp(min=1);st=.050*(y/m0.clamp(min=1e-4)).clamp(max=6)**1.7;hc=hc*(1-tip)+st*T([.80,1.,1.22])[:,None,None]*ha_*tip
        Nh=normal(XN,2.);wl=gauss(solid,14.).clamp(min=.02);zl=gauss(zh*solid,14.)/wl;Nl=normal(oT+Dc*torch.where(wl>.05,zl,zh)[0,0][...,None],6.);Nl=gauss(Nl.permute(2,0,1)[None],8.)[0].permute(1,2,0);Nl=Nl/Nl.norm(dim=-1,keepdim=True).clamp(min=1e-4);V_=(oT-Xh);V_=V_/V_.norm(dim=-1,keepdim=True);lit=0
        for p_,cc,k_,rg in hlamps:
            L_=T(p_)-Xh;q=L_.square().sum(-1,keepdim=True);gz=(1-(Nh*V_).sum(-1,keepdim=True).clamp(0,1))**2;hv=L_/q.sqrt().clamp(min=1e-4)+V_;hv=hv/hv.norm(dim=-1,keepdim=True).clamp(min=1e-4);sp=(Nh*hv).sum(-1,keepdim=True).clamp(0,1)**14
            
            if rg>1:lit=lit+k_*cc[None,None]*facing(Nl,L_,.55)*FLH*((1-metal)/(q+.12)*torch.exp(-q/1.0)+metal*.55/(q+.05)*torch.exp(-q/.05))
            else:lit=lit+k_*cc[None,None]*(facing(Nh,L_,.10)*(1+.5*gz)+1.8*sp)/(q+.035)*torch.exp(-q/rg)
        fr_,_=npz('handsfl',i);hcd=hc.clone()      # hand and gun without the pink of the shot, for the layered project
        if fr_ is None:y=(hc.mean(0,keepdim=True)/ha_).clamp(0,.4);hc=hc+lit.permute(2,0,1)*ha_*(.004+y*.40)*HL
        else:q_=fr_[:3]*{0:1.,1:.22}.get(a_f,0.)*FLR;hc=hc+q_/(1+.55*q_.amax(0,keepdim=True))      # rendered flash: falls off with distance, gun throws its shadow on the hand
        if shot=='A':                 # the rope fist is only a dark soft shape at the frame edge
            yy_,xx_=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij');e_=(sm((430-xx_)/170)*sm((400-yy_)/170))[None];hb_=disc(torch.cat([hc,hn[3:]])[None],25)[0];hbd=disc(torch.cat([hcd,hn[3:]])[None],25)[0];hcd=hcd*(1-e_)+hbd[:3]*T([.30,.36,.42])[:,None,None]*e_;hc=hc*(1-e_)+hb_[:3]*T([.30,.36,.42])[:,None,None]*e_;hn=torch.cat([hn[:3],hn[3:]*(1-e_)+hb_[3:]*e_]);ha_=hn[3:].clamp(min=1e-3)
        n_b=min([b-i for b in shots if b>=i] or [9]);yl=hc.mean(0,keepdim=True);gb=gauss(yl[None],1.9)[0];gr_=sm((gb-yl)/(gb*.55+.002)*1.5-.22)*gauss((rr<.085).float()[None,None],3)[0]*ha_
        run=(torch.exp(-((s_-.40)/.07)**2)*.35 if n_b==1 else 0)+(torch.exp(-((s_-.13)/.12)**2) if n_b==0 else 0)+(torch.exp(-((s_-.03)/.05)**2)*.5 if a_f==1 else 0)
        if not isinstance(run,int):hc=hc+gr_*run[None]*T([1.,.10,.42])[:,None,None]*GROOVE
        ring=torch.exp(-((s_+.002)/.007)**2)*sm((.05-rr)/.01)*ha_[0];hc=hc+ring[None]*T([1.,.10,.42])[:,None,None]*(.05+.75*(a_f==0)+.12*(a_f==1))
        hc=torch.nan_to_num(hc,nan=0.,posinf=0.,neginf=0.);chk('hc',hc);chk('z',z);wrap=gauss(z[None].clamp(max=.8),7)[0]*gauss(1-hn[None,3:],5)[0]*hn[3:]*.30;hnd=torch.cat([torch.nan_to_num(hcd,nan=0.,posinf=0.,neginf=0.)+wrap,hn[3:]]);hnd=gdown(hnd*(hn[3:].amax()>.01),i);SP_put('hands_gun',over(z,gauss(hnd[None],.62)[0]),gauss(hnd[None],.62)[0][3:]);hn=torch.cat([hc+wrap,hn[3:]]);hn=gdown(hn*(hn[3:].amax()>.01),i);hn=gauss(hn[None],.62)[0];z=over(z,hn);lay_out['hands']=hn;lay_out['z_hands']=hzz;SP_put('gun_glow',z)
    z=z+gauss(fl[None].clamp(max=4),26)[0]*.05*(1-(0 if hn is None else gauss(hn[None,3:],2.)[0]*.92))
    SP_put('muzzle_bloom',z);AXP=pov_axo(i);SEEN=lambda q,**k_:LOOK(q,i)
    if AXP is not None:
        aP,aA,aS=AXP;dB=LOOK(z,i)
        def SEEN(q,**k_):d=LOOK(q,i);up_=(d-dB).clamp(min=0);al=torch.maximum(sm((up_.amax(0,keepdim=True)-.22)/.25),sm(((dB-d).amax(0,keepdim=True)-.015)/.10));return (d*aS*(1-aA)+aP*(1-al)+d*al*aA+up_*(1-al)*aA).clamp(0,1)      # faint lights add to the animal, solid wings and leaves cover it
        if SPL[0] is not None:S_=SPL[0];S_.disp=lambda q,**k_:q;S_.put('axolotl_shadow',dB*aS,1-aS.amin(0,keepdim=True));S_.put('axolotl_pov',dB*aS*(1-aA)+aP,aA);S_.disp=SEEN
    z_b=z
    if LIFE2:z=life2(z,'front',i)
    if shot=='A' and i in(72,73):          # an out of focus seed lands on the cuff for these two frames only and is gone at f74
        yy_,xx_=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij');m_=torch.exp(-(((1919-xx_-350)/190)**2+((yy_-1005)/140)**2)**3)[None];z=z_b*m_+z*(1-m_)
    na,_=npz(f'{shot}_flyN',i) if os.environ.get('FLYN')=='1' else (None,None)
    if na is not None:z=over(z,torch.cat([na[:3]*.6,na[3:]]))
    SP_put('life_near',z)
    f=R3/f'AE/pov_master/near/{i:04d}.png'
    if f.exists() and not (pc.rp.V3 and shot=='B'):      # in B those leaves crossed right over the gun
        nr=png('AE/pov_master/near',i);dx=(7*math.sin(.24*i)+4*math.sin(.53*i+1));nr=torch.roll(nr,(int(dx*.4),int(dx)),(1,2));nr=disc(nr[None],17)[0];nr[:3]*=.42;keep=1-(hn[3:] if hn is not None else 0)*.0;z=over(z,nr*keep);lay_out['near']=nr
    SP_put('leaves_near',z);vd=SEEN(z)
    if AXP is not None and os.environ.get('MAPS'):      # final = ... + P*open - A*under : exact share of the animal's colour and alpha in the finished picture (display space, kick included)
        d_=LOOK(z,i);u_=(d_-dB).clamp(min=0);al_=torch.maximum(sm((u_.amax(0,keepdim=True)-.22)/.25),sm(((dB-d_).amax(0,keepdim=True)-.015)/.10));mp=Path(os.environ['MAPS']);mp.mkdir(parents=True,exist_ok=True)
        np.savez(mp/f'{i:04d}.npz',open=(1-al_)[0].cpu().numpy().astype('f4'),under=(d_*aS-d_*al_-u_*(1-al_)).permute(1,2,0).cpu().numpy()[...,::-1].astype('f4'))
    if shot=='B':
        ln=lens(i)
        if SPL[0] is not None:S_=SPL[0];dp=S_.disp;S_.disp=lambda q,**k_:q
        if ln is not None:vd=(vd*(1-ln[3:])+ln[:3]).clamp(0,1)
        if SPL[0] is not None:S_.put('axolotl_lens',vd,ln[3:] if ln is not None else torch.zeros_like(vd[:1]));S_.put('finish',vd);S_.disp=dp
    else:SP_put('finish',z)
    v=(vd*255).permute(1,2,0).cpu().numpy()[:,:,::-1]
    u8=np.clip(v,0,255).astype('u1').copy();md=cv.medianBlur(u8,5).astype('f4');ly=u8.astype('f4').mean(2);lm=md.mean(2);k=((ly<.72*lm)&(lm>110)&(cv.GaussianBlur((u8.min(2)>225).astype('f4'),(0,0),22)>.04)).astype('f4');k=cv.dilate(k,np.ones((3,3),'u1'))[...,None]      # lone black dots on the muzzle rim inside the pink flash
    v=v*(1-k)+md*k
    if VF and shot=='B' and 266<=i<=270:u8=np.clip(v,0,255).astype('u1');v=v+(VF(u8,i).astype('f4')-u8)
    v=np.clip(v,0,255)
    if SPL[0] is not None:S_=SPL[0];dp=S_.disp;S_.disp=lambda q,**k_:q;S_.put('fix',T(v[:,:,::-1].copy()/255).permute(2,0,1));S_.disp=dp      # repairs on the finished picture are a layer of their own, never part of the grain
    v=np.clip(v+GRAIN(i,v)+DI,0,255).astype('u1');OUT.mkdir(parents=True,exist_ok=True);cv.imwrite(str(OUT/f'{i:04d}.png'),v,[cv.IMWRITE_PNG_COMPRESSION,2])
    if SPL[0] is not None:m_=SPL[0].finish(OUT/f'{i:04d}.png');print('SPLIT',i,'grain p99',round(m_['grain_p99'],2),'max',round(m_['grain_max'],1),flush=True)
    if save:
        q=E/'pov_layers'/shot;q.mkdir(parents=True,exist_ok=True);np.savez(q/f'{i:04d}.npz',**{k:x.half().cpu().numpy() for k,x in lay_out.items()})
HITB=float(os.environ.get("HITB",".45"));HITR=float(os.environ.get("HITR","26"));BGAIR=float(os.environ.get('BGAIR','1'));NK=float(os.environ.get('NK','9'));RAIDL=float(os.environ.get('RAIDL','100'));RAIDG=float(os.environ.get('RAIDG','1.15'));AIRF=float(os.environ.get('AIRF','.40'));FLH=float(os.environ.get('FLH','2.4'));HL=float(os.environ.get('HL','1'));FOGR=float(os.environ.get('FOGR','24'));SHAFT=float(os.environ.get('SHAFT','1'));EXPO=float(os.environ.get('EXPO','1.6'));DI=np.random.default_rng(614).uniform(0,1,(H,W,1)).astype('f4')
if __name__=='__main__':
    import time;t=time.time();L=None if BGD else build();print('plates',round(time.time()-t,1),(torch.cuda.memory_allocated()>>20 if dev!='cpu' else 0),'MB',flush=True)
    for i in ids:
        lr=[] if not (LIFE2 and LIFE3) else [Path(LC.P)/shot/n/'npz'/f'{n}_{i:04d}.npz' for w_ in LC.ORDER for n in LC.ORDER[w_] if (Path('E:/GreenScreen_3D/AE/life/plates')/shot/n/'npz'/f'{n}_{i:04d}.npz').exists()]
        while os.environ.get('WAIT')=='1' and not all(q_.exists() and time.time()-q_.stat().st_mtime>4 for q_ in lr):time.sleep(2)
        if shot=='B':
            fr_=230+min(i-260,21) if i<281 else {281:252,282:253,283:253,284:254,285:254,286:255,287:255}[i]
            while os.environ.get('WAIT')=='1' and not all(q_.exists() and time.time()-q_.stat().st_mtime>4 for q_ in(R3/f'Leap/{AXV}/out1080/rgba/{k_:04d}.png' for k_ in(fr_,240))):time.sleep(2)
        while os.environ.get('WAIT')=='1' and not all((E/'platesP5'/n).exists() for n in(f'{shot}_hearts_{i:04d}.npz',f'hands_{i:04d}.npz')):time.sleep(2)
        need=[E/'platesP5'/f'hands_{i:04d}.npz',E/f'{SKB}/skin_{i:04d}.npz']+([E/'platesP5'/f'handsfl_{i:04d}.npz'] if pc.fired(i) or pc.fired(i-1) else [])
        while os.environ.get('WAIT')=='1' and not all(q_.exists() and time.time()-q_.stat().st_mtime>4 for q_ in need):time.sleep(2)
        t=time.time();frame(i,L,os.environ.get('SAVE')=='1');print('COMP',i,round(time.time()-t,1),flush=True)

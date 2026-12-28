"""Analytic sculpt (SDF) of the baby axolotl. 1 Blender unit = 100 px of the 1080p plate at f180.
Origin = main grip = rope centre at the near hand. +X image right, +Z up, -Y toward camera."""
import numpy as np
F=np.float32
R=0.228                                   # rope radius (measured 45.6 px)
def rope_c(z): return np.array([0.1997*z-0.0119*z*z,0.,z])
def rope_pt(th,s,rad):
    c=rope_c(s); t=rope_c(s+.01)-rope_c(s-.01); t/=np.linalg.norm(t)
    e1=np.array([t[2],0,-t[0]]); a=np.radians(th)
    return c+rad*(np.sin(a)*e1+np.cos(a)*np.array([0,-1.,0]))

# ---------- helpers
def spline(P,n):
    """Catmull-Rom through rows [x,y,z,r]"""
    P=np.asarray(P,float); Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); out=[]
    m=len(P)-1
    for u in np.linspace(0,m,n):
        i=min(int(u),m-1); t=u-i; a,b,c,d=Q[i:i+4]
        out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    out=np.array(out); out[:,3]=np.maximum(out[:,3],.004); return out
def chain(P,S):
    """distance to tapered tube along polyline S"""
    d=np.full(len(P),9,F)
    for a,b in zip(S[:-1],S[1:]):
        ab=b[:3]-a[:3]; L=ab@ab+1e-12
        q=P-a[:3].astype(F); t=np.clip((q@ab.astype(F))/L,0,1)
        q=q-t[:,None]*ab.astype(F)
        d=np.minimum(d,np.sqrt((q*q).sum(1))-(a[3]+t*(b[3]-a[3])))
    return d.astype(F)
def chain_param(P,S):
    best=np.full(len(P),9.); par=np.zeros(len(P)); n=len(S)-1
    for i,(a,b) in enumerate(zip(S[:-1],S[1:])):
        ab=b[:3]-a[:3]; q=P-a[:3]; t=np.clip(q@ab/(ab@ab),0,1)
        d=np.linalg.norm(q-t[:,None]*ab,axis=1); m=d<best; best[m]=d[m]; par[m]=(i+t[m])/n
    return par
def smin(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*k*.25
def smax(a,b,k): return -smin(-a,-b,k)
def ell(p,c,r):
    q=p-np.array(c,F); r=np.array(r,F)
    k0=np.sqrt(((q/r)**2).sum(1)); k1=np.sqrt(((q/(r*r))**2).sum(1))+1e-6
    return k0*(k0-1)/k1
def sph(p,c,r): return np.sqrt(((p-np.asarray(c,F))**2).sum(1))-r

# ---------- head frame: columns = right, up, forward (local r,u,f)
def _rot(axis,deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a)
    return {'x':np.array([[1,0,0],[0,c,-s],[0,s,c]]),'y':np.array([[c,0,s],[0,1,0],[-s,0,c]]),'z':np.array([[c,-s,0],[s,c,0],[0,0,1]])}[axis]
H=np.array([.835,-.10,.50])
HB=_rot('y',21)@_rot('z',8)@_rot('x',3)@np.array([[1,0,0],[0,0,-1],[0,1,0]]).astype(float)
def to_head(P): return (P-H.astype(F))@HB.astype(F)
def from_head(p): return np.asarray(p,float)@HB.T+H

MW=.335                                    # mouth half width
def mouth_curves(r):
    x=r/MW
    return -.125+.062*x*x, -.315+.252*x*x
def mouth2d(p):
    r,u=p[:,0],p[:,1]; ut,ub=mouth_curves(r)
    a=(u-ut)/np.sqrt(1+(2*.062*r/MW**2)**2); b=(ub-u)/np.sqrt(1+(2*.252*r/MW**2)**2)
    return smax(a,b,.02)
EYE_R=.088
EYES={}
def head_base(p):
    d=ell(p,(0,.075,.0),(.515,.40,.47))
    d=smin(d,ell(p,(0,-.11,.02),(.55,.31,.455)),.16)
    d=smin(d,ell(p,(0,-.015,.22),(.36,.20,.29)),.22)
    d=smin(d,ell(p,(0,-.26,.12),(.36,.18,.33)),.12)      # soft chin
    for s in(-1,1): d=smin(d,sph(p,(s*.375,-.035,.25),.085),.14)  # smile cheeks
    return d
def _solve_eyes():
    for s in(-1,1):
        r,u=s*.315,.115
        f=np.linspace(.0,.7,1401); p=np.stack([np.full_like(f,r),np.full_like(f,u),f],1).astype(F)
        d=head_base(p); i=np.where(d<0)[0].max(); q=p[i].astype(float)
        e=1e-2; g=np.array([(head_base((q+e*v)[None].astype(F))-head_base((q-e*v)[None].astype(F)))[0] for v in np.eye(3)]); g/=np.linalg.norm(g)
        look=g*.75+np.array([0,.05,.45]); look/=np.linalg.norm(look)
        EYES['L' if s<0 else 'R']=(q-g*.036,look)
_solve_eyes()
def head_sdf(P,full=False):
    p=to_head(P); d0=head_base(p)
    for c,l in EYES.values():
        d0=smin(d0,sph(p,c+np.array([0,.006,0]),EYE_R+.017),.075)
    d=d0
    m=mouth2d(p); front=np.clip((p[:,2]-.02)/.12,0,1)
    d=d-.012*np.exp(-((m-.012)/.028)**2)*front          # lip roll
    for s in(-1,1):                                      # dimple outside the corners
        d=smax(d,-sph(p,(s*.395,-.045,.385),.022),.05)
    for c,l in EYES.values():                            # socket + lid aperture (~62 deg cone)
        d=smax(d,-sph(p,c,EYE_R+.003),.006); d=smax(d,-sph(p,c+l*.088,.100),.016)
    # nostrils on snout surface
    for s in(-1,1): d=smax(d,-sph(p,(s*.080,.028,NOSE_F),.017),.022)
    cav=smax(m,.13-p[:,2],.06)
    d=smax(d,-cav,.026)
    return (d,d0,m,p) if full else d
f=np.linspace(.2,.8,1201); _p=np.stack([np.full_like(f,.078),np.full_like(f,.028),f],1).astype(F)
NOSE_F=float(f[np.where(head_base(_p)<0)[0].max()])

# ---------- body
TORSO=spline([[.80,.02,.30,.30],[.665,.06,.0,.315],[.60,.07,-.32,.385],[.525,.09,-.68,.395],[.39,.16,-.98,.33],[.16,.33,-1.17,.245]],26)
TAIL=spline([[.375,.17,-.98,.30],[.13,.36,-1.18,.24],[-.18,.43,-1.265,.185],[-.52,.36,-1.23,.142],[-.83,.22,-1.06,.105],[-1.04,.10,-.83,.070],[-1.14,.03,-.59,.026]],40)
def limb(pts,n=18): return spline(pts,n)
def finger(b,t,r0,r1,lift=.02):
    (a0,s0),(a1,s1)=b,t; o=[]
    for i,u in enumerate(np.linspace(0,1,8)):
        rad=R+r0*.62+(lift*np.sin(np.pi*min(u*1.1,1)))+(.03*(1-u)**2)
        r=r0+(r1-r0)*u
        if i>=6: r*=1.13                                  # soft pads
        o.append(np.r_[rope_pt(a0+(a1-a0)*u,s0+(s1-s0)*(u**.9),rad),r])
    return np.array(o)
def w4(p,r): return [*p,r]
LIMBS={}; HAND={}
def nrm(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
def free_limb(name,S_,E_,W_,rr,nf,spread,flen,palm_hint):
    S_,E_,W_=map(np.array,(S_,E_,W_)); fd=nrm(W_-E_); n=np.array(palm_hint,float); n=nrm(n-(n@fd)*fd); lat=np.cross(n,fd)
    P=W_+fd*.075; f=[]; J=[]
    for a_ in np.linspace(-spread,spread,nf):
        t=np.radians(a_); d=np.cos(t)*fd+np.sin(t)*lat; L=flen*(1-.16*abs(a_/spread)**2)
        b0=P+d*.045+lat*np.sin(t)*.02; pts=[]
        for i,u in enumerate(np.linspace(0,1,8)):
            r0=(.041-.012*u)*(1.14 if i>=6 else 1); pts.append(np.r_[b0+d*L*u+n*(.05*u*u-.012*np.sin(np.pi*u)),r0])
        f.append(np.array(pts)); J.append((pts[1][:3],pts[4][:3],pts[7][:3]))
    LIMBS[name]=dict(arm=limb([[*S_,rr[0]],[*((S_+E_)/2+.0*n),(rr[0]+rr[1])/2],[*E_,rr[1]],[*((E_+W_)/2),(rr[1]+rr[2])/2],[*W_,rr[2]],[*P,rr[2]*.95]],22),palm=(P,.078),f=f)
    HAND[name]=dict(S=S_,E=E_,W=W_,fd=fd,n=n,lat=lat,J=J)
free_limb('armN',(.86,-.05,-.13),(1.08,-.34,-.29),(1.15,-.62,-.10),(.140,.116,.082),4,42,.27,(-.5,.2,-.9))
free_limb('armF',(.45,.0,-.12),(.19,-.27,-.29),(.10,-.55,-.10),(.135,.114,.082),4,42,.27,(.5,.2,-.9))
free_limb('legN',(.70,-.02,-.90),(.93,-.25,-1.06),(.97,-.49,-1.20),(.190,.145,.094),5,58,.235,(-.3,.5,-.8))
free_limb('legF',(.28,.0,-.92),(.04,-.22,-1.06),(.0,-.46,-1.20),(.185,.145,.094),5,58,.235,(.3,.5,-.8))
# gills: pts in world, base inside the skull -> tip
GILLS={
 'L1':[[.68,.10,.80,.115],[.555,.12,1.00,.082],[.52,.10,1.20,.050],[.545,.04,1.385,.016]],
 'L2':[[.55,-.06,.72,.110],[.36,-.24,.87,.076],[.20,-.36,1.01,.047],[.08,-.40,1.20,.015]],
 'L3':[[.46,-.08,.52,.105],[.26,-.25,.555,.070],[.10,-.35,.63,.044],[-.06,-.38,.78,.014]],
 'R1':[[1.13,.16,.68,.105],[1.27,.17,.80,.070],[1.345,.13,.90,.043],[1.385,.05,1.03,.014]],
 'R2':[[1.20,.14,.46,.100],[1.375,.15,.49,.067],[1.50,.10,.53,.041],[1.625,.02,.61,.013]],
 'R3':[[1.17,.12,.25,.100],[1.33,.13,.20,.066],[1.44,.08,.155,.040],[1.565,.0,.12,.013]]}
GILLS={k:spline(v,16) for k,v in GILLS.items()}

def culled(P,S,m,fn=chain):
    lo=(S[:,:3]-S[:,3:]).min(0)-m; hi=(S[:,:3]+S[:,3:]).max(0)+m
    i=np.where(((P>lo.astype(F))&(P<hi.astype(F))).all(1))[0]; d=np.full(len(P),9,F)
    if len(i): d[i]=fn(P[i],S)
    return d
def limb_sdf(P,L):
    M=.22; d=culled(P,L['arm'],M)
    c,r=L['palm']; d=smin(d,sph(P,c,r),.06)
    fs=np.full(len(P),9,F)
    for s in L['f']: fs=smin(fs,culled(P,s,M),.022)
    d=smin(d,fs,.05)
    return d
def body_sdf(P,full=False):
    P=P.astype(F); g={}
    hs=np.array([[*H,.62]])
    lo=(H-.68).astype(F); hi=(H+.68).astype(F)
    i=np.where(((P>lo)&(P<hi)).all(1))[0]
    dh=np.full(len(P),9,F); aux=dict(d0=dh.copy(),m=dh.copy(),p=np.zeros_like(P))
    if len(i):
        dh[i],aux['d0'][i],aux['m'][i],aux['p'][i]=head_sdf(P[i],True)
    g['torso']=culled(P,TORSO,.3); g['tail']=culled(P,TAIL,.3)
    d=smin(g['torso'],g['tail'],.10)
    for k,L in LIMBS.items():
        g[k]=limb_sdf(P,L); d=smin(d,g[k],.07 if k.startswith('leg') else .055)
    gl=np.full(len(P),9,F)
    for k,S in GILLS.items():
        g['gill'+k]=culled(P,S,.25); gl=smin(gl,g['gill'+k],.03)
    # gills must not fill eyes / mouth: they sit behind, only blend with outer skull
    g['head']=dh; hd=smin(dh,gl,.10)
    # fade the head/torso blend off inside the mouth
    dt=d; ins=np.where((aux['d0']<-.02),1,0)
    dd=smin(hd,dt,.09)
    cav=np.full(len(P),9,F)
    if len(i): cav[i]=smax(aux['m'][i],.13-aux['p'][i][:,2],.06)
    dd=smax(dd,-cav,.026)
    return (dd,g,aux) if full else dd

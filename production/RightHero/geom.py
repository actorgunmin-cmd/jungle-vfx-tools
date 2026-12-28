"""Shape, motion and placement of the plant (numpy only; used by build.py and layout.py).
Spines are written as (x,y,depth) in the frame-199 picture."""
import numpy as np
from pathlib import Path
from veins import phase
R=Path(__file__).resolve().parent;CR=np.load(R/'cam_rig.npy');N=360;T=np.arange(N)
CM=CR[:,:16].reshape(-1,4,4);LENS=CR[:,16]*1920/36;RIG=CR[:,17:]
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def nz(v):v=np.asarray(v,float);return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
# The new leaves stand deeper than the old frond. This keeps the ORIGINAL rig move, dip included, equal in picture terms.
FOLLOW=.36
OFF=RIG+(RIG-RIG[199])*[FOLLOW,0,FOLLOW]
# Clearance only where the leaves crossed the hearts/cable (f256-290) and the bowed face (f298-359). Down or right, never up.
_bell=sm((T-256)/17)*sm((290-T)/13);_late=sm((T-298)/24)
EXTRA=np.stack([.105*_late,0*T,-.165*_bell-.04*_late],1);OFF=OFF+EXTRA
def pt(x,y,d):
    q=np.array([(x-960)*d/LENS[199],(540-y)*d/LENS[199],-d,1.]);return (CM[199]@q)[:3]-OFF[199]
def project(P,i):
    q=(np.asarray(P)+OFF[i]-CM[i][:3,3])@CM[i][:3,:3];return np.stack([960-LENS[i]*q[...,0]/q[...,2],540+LENS[i]*q[...,1]/q[...,2]],-1),-q[...,2]
def catmull(P,n):
    P=np.array(P,float);P=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);q=np.linspace(0,len(P)-3-1e-6,n*4);i=q.astype(int);t=(q-i)[:,None]
    a,b,c,d=P[i],P[i+1],P[i+2],P[i+3];o=.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(o,axis=0),axis=1))];z=np.linspace(0,s[-1],n);return np.stack([np.interp(z,s,o[:,k]) for k in range(3)],1)
CAM=CM[199][:3,3]-OFF[199]
class Leaf:
    def __init__(s,name,P,tex=0,width=.30,face=(.75,.65),twist=(0,0),fold=.30,rip=.014,ph=0.,wmax=.42,pet=.10,amp=1.,beads=16,drip=None,res=1.,base=0):
        s.__dict__.update(name=name,tex=tex,fold=fold,rip=rip,ph=ph,amp=amp,beads=beads,drip=drip,res=res)
        C=catmull([pt(*p) for p in P],241);k=int(pet*240);s.full=C;s.S=catmull(C[k:],241);s.U=np.linspace(0,1,241)
        s.L=np.linalg.norm(np.diff(s.S,axis=0),axis=1).sum();s.width=width;s.tw=twist;s.wmax=wmax;s.fa=face
        root=pt(2012+base,1560,1.40);s.pet=catmull(np.vstack([root,(root*.45+C[0]*.55)+[0,0,-.01],C[:k+3:max(1,k//4)],C[k+2]]),60)
    def spine(s,m):
        """m = amounts of (lift, side, roll) displacement; zero = rest."""
        t=nz(np.gradient(s.S,axis=0));n=s.fa[0]*nz(CAM-s.S)+s.fa[1]*np.array([0,0,1.]);n=nz(n-(n*t).sum(1,keepdims=True)*t);x=np.cross(t,n)
        a=(s.tw[0]+(s.tw[1]-s.tw[0])*sm(s.U)+m[2]*s.U**1.4+.07*np.sin(5.2*s.U+s.ph))[:,None];n,x=n*np.cos(a)+x*np.sin(a),x*np.cos(a)-n*np.sin(a)
        w=(s.U**1.9*s.L)[:,None];return s.S+w*(m[0]*np.array([0,0,1.])+m[1]*nz(x)),x,n
    def pos(s,u,v,m=(0,0,0)):
        S,X,Q=s.spine(m);f=lambda A:np.stack([np.interp(u,s.U,A[:,k]) for k in range(3)],-1)
        uc=np.clip(u,0,1);g=np.log(.5)/np.log(s.wmax);w=np.sin(np.pi*uc**g)**.86*(1-.55*sm((uc-.66)/.30))+.018*(1-uc)
        w=w*s.width*s.L*.5*(1+.035*np.sin(13*u+3*s.ph+2*np.sign(v))+.022*np.sin(31*u+s.ph-np.sign(v)))
        a=np.abs(v);q=phase(u,v,s.tex);d=np.abs(q-np.round(q));env=np.clip(np.sin(np.pi*uc),0,1)**.5
        h=s.fold*(np.sqrt(a*a+.006)-.077)*w-.34*w*a**2.7+s.L*env*(s.rip*a**2.2*np.sin(11*u+s.ph+1.7*np.sign(v))+.40*s.rip*a**4*np.sin(29*u+2.3*s.ph+np.sign(v)))+s.L*.0024*np.sin(np.pi*d)*(1-a**4)*sm((a-.04)/.30)*env*(.55+.45*np.sin(4.3*u+s.ph+np.sign(v)))
        return f(S)+(v*w)[...,None]*f(X)+h[...,None]*f(Q)
    def surf(s,u,v,m=(0,0,0)):
        e=2e-3;p=s.pos(u,v,m);n=np.cross(s.pos(u,v+e,m)-s.pos(u,v-e,m),s.pos(np.minimum(u+e,1),v,m)-s.pos(np.maximum(u-e,0),v,m));return p,nz(n)
    def grid(s):
        nu,nv=int(230*s.res),int(57*s.res)|1;U=np.linspace(0,1,nu);V=np.sin(np.linspace(-1,1,nv)*1.44)/np.sin(1.44);u,v=np.meshgrid(U,V,indexing='ij');return nu,nv,u.ravel(),v.ravel()
from layout_def import LAYOUT
LEAVES=[Leaf(**q) for q in LAYOUT]
# Wind: slow swell with a traveling delay per leaf; muzzle pressure arrives as a small damped push.
EV=np.loadtxt(R.parent/'AE/events.csv',delimiter=',',skiprows=1);SHOTS=[(int(e[0]),e[1],e[2],e[8]) for e in EV if e[7] and e[5]]
def shock(P):
    o=np.zeros(N)
    for j,x,y,p in SHOTS:
        q,_=project(P,j);r=np.hypot(*(q-[x,y]));t=np.maximum(T-j-r/560,0);o+=p*np.sin(.50*t)*np.exp(-t/6.5-r/560)
    return o
def motion(l):
    g=.55+.35*np.sin(.031*T+.4)*np.sin(.0137*T+1.9);p=l.ph;d=T-2.2*p
    lift=l.amp*g*(.026*np.sin(.092*d+p)+.010*np.sin(.187*d+2.1*p));side=l.amp*g*(.017*np.sin(.071*d+1.3*p+1)+.007*np.sin(.223*d+p))
    roll=l.amp*g*(.085*np.sin(.083*d+1.8*p+.6)+.030*np.sin(.241*d+p));s=np.clip(shock(l.S[190]),-.9,.9)
    vz=np.gradient(OFF[:,2]);lag=np.zeros(N);vel=0.      # tips trail the rig's quick dip, then settle
    for i in range(1,N):vel=.80*vel-.075*lag[i-1]-.55*(vz[i]-vz[i-1]);lag[i]=lag[i-1]+vel
    lag=np.clip(lag/l.L,-.10,.10)
    return np.stack([lift+.018*s+.5*lag,side+.012*s,roll+.07*s],1)

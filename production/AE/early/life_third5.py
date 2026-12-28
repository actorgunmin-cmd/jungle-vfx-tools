"""3P muzzle hearts v2: every shot is a burst = one main heart + 4-6 small ones in a narrow fan + chips; between shots a small after-burst. -> life_T5.npz"""
import re
s=open('E:/GreenScreen_3D/AE/early/life_third2.py').read()
a=s.index('times=np.arange');exec(s[:a])
times=np.arange(-1,360.01,.5);ok=[b for b in sorted(SH) if b<275 and trk[b,5]>0 and trk[b,6]>=.25];SC=2.6;H=[];S_=[];SHD=[];TRK=[]
ex=[b for b in range(24,275) if b not in ok and (b-1 in ok) and trk[b,5]>0 and trk[b,6]>=.25]
def vis_(t,p):
    i=int(np.clip(round(t),0,359));q=proj(i,p);return q[2]>1.1 and -300<q[0]<2220 and -300<q[1]<1380
def rz(r):return np.array([[math.cos(r),-math.sin(r),0],[math.sin(r),math.cos(r),0],[0,0,1]])
def heart(b,mu,ax,fx,u,up,k0,d0,v,spin,ph,life,drag):
    M=[];Z=[]
    for t in times:
        a=t-b;DD=d0+(v*(1-math.exp(-drag*a))/drag if a>0 else v*a)
        if a<-.5 or a>life or not vis_(t,mu+u*DD):M.append(np.eye(4));Z.append(0.);continue
        w=min(1.,(a+.5)/.5);k=k0*(.55+.45*w)*(1-max(0,a/life)**4*.75);A=np.eye(4);A[:3,:3]=frame(fx,up)@rz(ph+spin*max(0,a))*k;A[:3,3]=mu+(u if a>0 else unit(ax*(1-w)+u*w))*DD;M.append(A);Z.append(k)
    return b,np.array(M),np.array(Z)
for b in sorted(ok+ex):
    if 72<=b<98 or b>=260:continue
    fired=b in ok;g=np.random.default_rng(5000+b);mu=ray(b,*xy[b],Z0);ax=unit(Q[b]@D[b]);up=Q[b]@np.array([0,1,0.]);sx=unit(np.cross(ax,up));sy=np.cross(sx,ax);cz=Q[b][:,2]
    an=math.acos(np.clip(ax@cz,-1,1));tg=math.radians(42);fx=ax if an<tg else unit(unit(ax-cz*(ax@cz))*math.sin(tg)+cz*math.cos(tg));KH=.0215*SC*(1.12 if SH.get(b,0)>.86 else 1.)
    if fired:
        e1,e2=g.normal(size=2)*.02;v=g.uniform(1.15,1.45)*.25;d0=g.uniform(.18,.26)*.36
        H.append((*heart(b,mu,ax,fx,unit(ax+sx*e1+sy*e2),up,KH,d0,v,g.uniform(.06,.16)*g.choice([-1,1]),g.uniform(-.2,.2),9,.02),PINK[b%5]));TRK.append((b,*(mu/SC),*ax,d0/SC,v/SC,*ax))
    n=int(g.integers(4,7)) if fired else 3;th0=g.uniform(0,6.28)
    for j in range(n):          # evenly round the bore, so they open like a fan instead of a clump
        th=th0+6.283*j/n+g.uniform(-.4,.4);c_=g.uniform(.10,.36);u=unit(ax+(sx*math.cos(th)+sy*math.sin(th))*c_);tilt_=unit(fx+(sx*g.normal()+sy*g.normal())*.22)
        S_.append((*heart(b+(0 if fired else 0),mu,ax,tilt_,u,up,KH*g.choice([.38,.47,.56,.68],p=[.25,.3,.27,.18]),g.uniform(.10,.62)*.36,g.uniform(.45,1.15)*.25,g.uniform(.1,.35)*g.choice([-1,1]),g.uniform(-.5,.5),g.uniform(3.5,7),g.uniform(.05,.22)),PINK[int(g.integers(5))]))
    for j in range(int(g.integers(9,14)) if fired else 5):
        th=g.uniform(0,6.28);c_=g.uniform(.2,.95);dr=unit(ax+(sx*math.cos(th)+sy*math.sin(th))*c_);sp=g.uniform(.2,.62)*SC*.8;dg=g.uniform(.45,1.);life=1.6+3.4*g.random()**1.3;k0=(.0045+.0085*g.random()**2)*SC*.72;sa=unit(g.normal(size=3));sr=g.uniform(.4,1.6);M=[];Z=[]
        for t in times:
            a=t-b;pp=mu+dr*(.02*SC+sp*(1-math.exp(-dg*max(a,0)))/dg)-Q[180]@np.array([0,.0065*SC,0])*a*a
            if a<0 or a>life or not vis_(t,pp):M.append(np.eye(4));Z.append(0.);continue
            k=k0*(1-(a/life)**2.5);A=np.eye(4);A[:3,:3]=frame(rodr(sa,sr*a+j)@ax,up)*max(k,.002);A[:3,3]=pp;M.append(A);Z.append(k if k>.003 else 0.)
        SHD.append((b,np.array(M),np.array(Z),PINK[j%5]))
O=dict(np.load(E+'life_T2.npz'));AL=H+S_+SHD
vis2=[]
for i in list(range(24,72))+list(range(100,260)):
    j=int((i+1)*2)
    if any(h[2][j]>0 and (lambda q:-40<q[0]<1960 and -40<q[1]<1120)(proj(i,h[1][j][:3,3])) for h in AL):vis2.append(i)
O.update(track=np.array(TRK),nmain=len(H),nheart=len(H)+len(S_),hb=[h[0] for h in AL],hM=np.array([h[1] for h in AL]),hZ=np.array([h[2] for h in AL]),hC=np.array([h[3] for h in AL]),hsh=np.minimum(O['hsh'],.10),bursts=np.array(sorted(b for b in ok+ex if not(72<=b<98 or b>=260))),fired=np.array(ok))
np.savez(E+'life_T5.npz',**O);open(E+'frames5.txt','w').write(' '.join(map(str,vis2)));print('main',len(H),'small',len(S_),'chips',len(SHD),'extra',len(ex),'frames',len(vis2),vis2)

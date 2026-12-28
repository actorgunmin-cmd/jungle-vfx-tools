"""Two first-person shots in optical camera coordinates (right, down, forward)."""
from pathlib import Path
import numpy as np, cv2 as cv, math,sys
D=Path(__file__).resolve().parent
for name in ['rgba','glow','qa']:(D/name).mkdir(exist_ok=True)
cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
F=28/36*1920
W,H=1920,1080
origin=np.array([960.,540.])
T=np.loadtxt(D.parent/'POV/track.csv',delimiter=',',skiprows=1)
ids=T[:,0].astype(int).tolist()
assert ids==[*range(72,100),*range(260,288)]
MUZ=np.zeros((360,6));MUZ[ids,:2]=T[:,1:3];MUZ[ids,2:4]=T[:,3:5];MUZ[ids,4:]=1.
pos=np.zeros((360,3));pos[ids]=T[:,5:8]*[1,-1,-1]
direction=np.zeros((360,3));direction[ids]=T[:,8:11]*[1,-1,-1]
M=np.tile(np.eye(3),(360,1,1))
def project(x):
    return origin+x[...,:2]*(F/x[...,2:3])
def unproject(uv,z):return np.r_[(np.array(uv)-origin)*z/F,z]
def unit(a):return a/np.maximum(1e-8,np.sqrt(np.sum(a*a,axis=-1,keepdims=True)))
def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)
def seg(i):return 260 if i>200 else 72
def first(b):return max(b,seg(b))
def trajectory(t,b):
    """Momentum carries heart forwards, magic pressure gradually lifts it, then it tumbles."""
    start=first(b);p=pos[start];u=direction[start]
    a=max(t-b,0.)
    phase=math.sin(b*1.871)
    drive=.408+.024*phase
    r=p+u*(a*drive)
    if b<200:
        r+=np.array([-.00135+.00195*phase,-.0048-.0016*math.cos(b*.4),-.0045])*(a*a)
        r+=np.array((.0032*math.sin(.38*a+phase),-.003*math.cos(.4*a+phase),0.))*a
    elif b==270:
        endp=unproject([960,480],(p+u*drive*5)[2])
        r+=(endp-(p+u*drive*5))*(a/5.)*(1-math.exp(-2*a))/(1-math.exp(-10))
        r[0]-=.0044*a*(5-a)
    else:
        u2=math.sin(b*1.7)
        r+=np.array([.0026+.0026*u2,-.0042-.0034*math.sin(b*.32),-.0021])*(a*a)
        r+=np.array([math.sin(.26*a+phase)*.007,math.cos(.38*a+phase)*.003,0.])*a
    return r
def hearts(i):
    for b in range(i-i%5-25,i+1,5):
        t=i-b
        if t>=24 or (b==270 and t>5):continue
        p=trajectory(i,b);z=p[2];xy=project(p)
        d=(project(trajectory(i+.4,b))-project(trajectory(max(b,i-.4),b)))/(.4 if t==0 else .8)
        size=F*(.032+.103*(1-math.exp(-t*1.24))+.006*math.sin(.86*b)*smooth(t/2))/z
        spin=(.28*math.sin(.18*t+.33*b),.35*math.cos(.26*t+.12*b),.17*math.sin(.19*t+.8*b))
        fade=(1.-smooth((t-17)/7))
        yield b,xy,z,d,size,spin,fade
def allocate():
    rnd=np.random.default_rng(97002)
    U=rnd.uniform
    arr=[]
    for b in [*range(45,100,5),*range(235,288,5)]:
        start=first(b)
        p=pos[start];u=direction[start]
        axis=unit(np.cross(u,np.array([0.,1.,0.])))
        axis2=unit(np.cross(axis,u))
        for typ,num in [(0,5),(1,9),(2,31),(3,21),(4,16)]:
            for j in range(num):
                ph=U(0.,6.28);a=(j+U(-.27,.27))*6.283/num+.1*b
                d=math.cos(a)*axis+math.sin(a)*axis2
                scatter=b>=200
                r=U(.15,.42) if typ<2 else U(.018,.19)
                hit=U(.35,1.30)
                layer=U(.6,1.7)
                birth=b+U(.08,1.22)+hit*.71
                center=p+hit*u+d*r
                twist=np.cross(d,u)*(1 if scatter else -1)*U(.1,.87)
                force=d*U(.85,2.64)+twist+u*U(-1.53,.81)
                scale=U(.044,.136)
                life=U(.65,1.22)
                drag=U(1.52,2.66)
                fall=U(.53,1.13)
                power=U(.82,1)
                spin=U(-10.,10.)
                if typ==0 and j==0:
                    scale=U(.125,.22);center+=d*.18
                    force-=u*.83
                if typ==1:
                    scale*=.31
                    life*=.71
                    power*=.87
                if typ>=2:
                    scale=U(.00085,.0031)
                    power=U(.24,.76)
                    if typ==2:
                        fall*=.31;life*=.82;force*=1.46
                    if typ==3:
                        life*=.51;scale*=.88;fall*=2.48;force*=1.34
                    if typ==4:
                        scale*=1.57;drag*=1.6;force*=.8;fall*=.43
                arr.append([birth,life,*center,*force,drag,fall,scale,power,ph,spin,typ,b])
    return np.array(arr)
data=allocate()
def flight(t,k):
    t0,life,x,y,z,vx,vy,vz,drag,settle,size,alpha,ph,spin,typ,born=data[k].T
    age=np.maximum(0.,(t-t0)/24)
    el=(1-np.exp(-drag*age))/drag
    drift=age-el
    up=1 if t<200 else -1
    x=x+vx*el+drift*(-.16*up+.15*np.sin(ph))+.04*(np.sin(6.1*age+ph)-np.sin(ph))
    y=y+vy*el+settle*drift+.025*(np.sin(5.3*age+ph*1.7)-np.sin(ph*1.7))
    z=z+vz*el+.074*(np.sin(3.9*age+ph)-np.sin(ph))-.045*drift
    p=np.column_stack((x,y,z))
    return project(p),p
def active(i):
    t0,life=data[:,0],data[:,1]
    k=np.where((i>=t0)&(i<=t0+24*life))[0]
    xy,xyz=flight(i,k)
    size=data[k,10]*F/xyz[:,2]
    r=size*.75+40
    x,y=xy.T
    keep=(x>-r)&(x<W+r)&(y>-r)&(y<H+r)&(xyz[:,2]>.52)
    k=k[keep]; xy=xy[keep]; xyz=xyz[keep]; size=size[keep]
    age=(i-data[k,0])/24
    life=data[k,1]
    alpha=data[k,11]*smooth(age/.094)*smooth((life-age)/(.30*life))
    center=np.hypot(xy[:,0]-965.,xy[:,1]-470.)
    alpha*=.06+.94*smooth((center-.39*size-48.)/170)
    k2=alpha>.006
    k=k[k2]; xy=xy[k2]; xyz=xyz[k2]; size=size[k2]; alpha=alpha[k2];age=age[k2]
    velocity=(flight(i+.5,k)[0]-flight(i-.5,k)[0])
    return k,xy,xyz,size,velocity,alpha,age
if __name__=='__main__':
    print('tip alignment error',np.max(np.abs(project(pos[ids])-MUZ[ids,:2])))
    for i in (72,75,83,91,99,260,265,270,274,275,276,283):
        print(i,'active particles',len(active(i)[0]),'heart positions',[(b,p.round(0).tolist(),int(s)) for b,p,z,d,s,*_ in hearts(i)])



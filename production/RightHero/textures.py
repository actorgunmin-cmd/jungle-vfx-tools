"""Leaf anatomy for the right foreground plant -> tex/leaf_{0..3}_{A,B}.png (16 bit data)
A = height, vein, damage, opacity   B = tone, wet film, mottling, tertiary veins
rows: bottom = petiole, top = tip; columns = full blade width."""
import numpy as np, cv2 as cv
from pathlib import Path
from scipy.spatial import cKDTree
cv.setNumThreads(3)
D=Path(__file__).resolve().parent/'tex';D.mkdir(exist_ok=True)
H,W=3072,1024;ASP=.33
u,v=np.meshgrid((np.arange(H)+.5)/H,(np.arange(W)+.5)/W*2-1,indexing='ij')
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def noise(rng,cells,oct=4,ay=1.):
    out=np.zeros((H,W),np.float32);a=1.
    for o in range(oct):
        n=cells*2**o;out+=a*cv.resize(rng.random((int(n*ay)+3,max(2,int(n*ASP))+3)).astype('f'),(W,H),interpolation=cv.INTER_CUBIC);a*=.5
    lo,hi=np.percentile(out,[.5,99.5]);return np.clip((out-lo)/(hi-lo),0,1)
def cells(rng,n):
    g=np.sqrt(ASP/n);a,b=np.meshgrid(np.arange(-1,1/g+2),np.arange(-1,ASP/g+2),indexing='ij')
    p=(np.stack([a.ravel(),b.ravel()],1)+rng.uniform(-.36,.36,(a.size,2)))*g
    d,_=cKDTree(p).query(np.stack([u.ravel(),(v.ravel()*.5+.5)*ASP],1),k=2,workers=3)
    return ((d[:,1]-d[:,0])*np.sqrt(n/ASP)).reshape(H,W).astype('f')
from veins import phase
if __name__=='__main__':
  for k in range(4):
    rng=np.random.default_rng(910+k);av=np.abs(v)
    n1=noise(rng,5);n2=noise(rng,34,3);n3=noise(rng,3,5);n4=noise(rng,12,4)
    q=phase(u,v,k)+(n1-.5)*.22;d=np.abs(q-np.round(q))
    wid=.050*(1-.60*av)+.010;sec=np.exp(-(d/wid)**2)*sm((1.03-av)/.14)
    # finer intermediate laterals between the main ones, broken up along their run
    d2=np.abs(d-.5);inter=np.exp(-(d2/.030)**2)*sm((.9-av)/.3)*(.35+.65*n4)
    mid=np.exp(-(av/(.050*(1-.74*u)+.005))**2)
    ter=np.exp(-(cells(rng,1700)/.085)**2);qua=np.exp(-(cells(rng,15000)/.13)**2)
    vein=np.clip(np.maximum.reduce([mid,sec*.80,inter*.36,ter*.30,qua*.12]),0,1)
    X=(v*.5+.5)*ASP;dam=np.zeros((H,W),'f')
    for _ in range([3,4,2,5][k]):                       # small insect holes, no long black splits
        cu,cx=rng.uniform(.2,.86),rng.uniform(.10,.90)*ASP;r=rng.uniform(.003,.0085)
        dam=np.maximum(dam,1.6-np.hypot(u-cu,(X-cx)*rng.uniform(.8,1.5))/(r*(.55+.9*n2)))
    dam=np.maximum(dam,.55+(n2-.64)*7*sm((av-.965)/.03)*sm((n1-.55)*5))   # sparse nibbled margin
    op=(dam<1).astype('f');dist=cv.distanceTransform(op.astype('u1'),cv.DIST_L2,5)
    necro=np.exp(-dist/(5+12*n1))*(.5+.5*n2);edge=sm((u-.955)/.045)*.8*n1+sm((av-.955)/.045)*.55*sm((n3-.5)*4)
    spot=np.zeros((H,W),'f')
    for _ in range(rng.integers(16,34)):
        cu,cx=rng.random(),rng.random()*ASP;r=rng.uniform(.0010,.0036)
        a,b,c,e=int((cu-3*r)*H),int((cu+3*r)*H),int((cx-3*r)/ASP*W),int((cx+3*r)/ASP*W);sl=np.s_[max(a,0):max(b,0),max(c,0):max(e,0)]
        spot[sl]=np.maximum(spot[sl],np.clip(1.25-np.hypot(u[sl]-cu,X[sl]-cx)/r*(.75+.5*n2[sl]),0,1))
    dmg=np.clip(necro+edge+.8*spot,0,1)
    quilt=np.sin(np.pi*d)**.8*(1-av**6)
    h=.50+.22*quilt-.24*sec-.36*mid-.07*inter-.07*ter-.03*qua+.10*(n4-.5)-.08*dmg
    # Water: large broken sheets, thicker beside the veins, dry islands between them.
    film=sm((noise(rng,4,4,1.6)-.50)*4.2+.28*sec+.35*mid-.10+.5*(n4-.5))
    def put(name,ch):cv.imwrite(str(D/name),(np.clip(np.stack([ch[2],ch[1],ch[0],ch[3]],-1)[::-1],0,1)*65535).astype('u2'),[cv.IMWRITE_PNG_COMPRESSION,3])
    put(f'leaf_{k}_A.png',(h,vein,dmg,cv.GaussianBlur(op,(0,0),.8)));put(f'leaf_{k}_B.png',(n3,film,n4,ter))
    print(k,float(1-op.mean()),float(film.mean()),flush=True)

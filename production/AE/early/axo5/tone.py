"""tone.py <k> <frames> <out dir> : A10 with only the animal's own mid tones and colour lowered (2D, exact share from maps_A10). highlights, eyes, crown, darks, background stay
new = frame + (P' - P)*open ; P = the 1080 pass as the comp shows it"""
import sys,cv2 as c,numpy as n
from pathlib import Path
sys.argv,A=[sys.argv[0]],sys.argv;sys.path[:0]=['axo5','.'];import qhd5 as Q
ss=lambda x,a,b:(lambda t:t*t*(3-2*t))(((x-a)/(b-a)).clip(0,1))
def grade(p,a,k):
    al=n.maximum(a,1e-4)[...,None];x=(p/al).clip(0,1);y=x@n.float32([.0722,.7152,.2126])
    yb=c.GaussianBlur(y*a,(0,0),6)/n.maximum(c.GaussianBlur(a,(0,0),6),1e-3)        # broad light, so skin detail keeps its contrast
    mid=ss(yb,.12,.34)*(1-ss(yb,.42,.66));hi=ss(y-yb,.10,.24)                          # small shine is left alone
    hsv=c.cvtColor(x.astype('f4'),c.COLOR_BGR2HSV);skin=ss(hsv[...,0],70,110)*(1-ss(hsv[...,0],215,245))*ss(hsv[...,1],.06,.16)   # green to blue skin only: not the gills, mouth, crown gold
    skin=c.GaussianBlur(skin.astype('f4'),(0,0),1.5)
    w=mid*(1-hi)*(.35+.65*skin);g=1-k*w;z=x*g[...,None];L=(z@n.float32([.0722,.7152,.2126]))[...,None];z=L+(z-L)*(1-k*.9*(w*skin)[...,None])
    return z*a[...,None]
def run(i,k,out,src='A10'):
    P=Q.kick(Q.rd(f'axo5/in_{src}/rgba/{i:04d}.png'),i).clip(0,1);m=n.load(f'axo5/maps_{src}/{i:04d}.npz')['open'];F=c.imread(f'axo5/{src}/A/{i:04d}.png').astype('f4')
    N=F+255*(grade(P[...,:3],P[...,3],k)-P[...,:3])*m[...,None]*(P[...,3:]>.004);Path(out).mkdir(parents=True,exist_ok=True);N=N.clip(0,255).round().astype('u1');c.imwrite(f'{out}/{i:04d}.png',N)
    M=(P[...,3]>.98)&(m>.9);r=[]
    for q in(F,N.astype('f4')):
        y=q[M]@n.float32([.0722,.7152,.2126])/255;s=q[M];r.append('Y5/50/95 '+' '.join(f'{v:.2f}' for v in n.percentile(y,(5,50,95)))+' sat %.2f'%n.median((s.max(1)-s.min(1))/n.maximum(s.max(1),1)))
    print(i,k,' | '.join(r),'changed outside animal',int((n.abs(N-F).max(2)>0)[P[...,3]<=.004].sum()))
if __name__=='__main__':
    for i in map(int,A[2].split(',')):run(i,float(A[1]),A[3])

"""contact.py out frames(comma) [gain]  tight contact shade of the axolotl's hands and feet on rope, cloth and scope. A new layer 'contact' between actor_bounce and axolotl; nothing else changes"""
import sys,csv,os,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,'ropefix');import ropefix as R
cv2.setNumThreads(2);H,W=1080,1920
G=lambda a,s:cv2.GaussianBlur(a.astype('f4'),(0,0),s)
sm=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
CT={}
for f in 'abc':
    for q in csv.DictReader(open(f'../../Leap/v4/play/{f}_contacts.csv')):CT.setdefault((f,int(q['i'])),{})[q['limb']]=(float(q['x']),float(q['y']),q['surface'])
def pts(i):return CT.get(('a' if i<=73 else 'b' if i<=145 else 'c',i),{})
def layer(i,ax,body,gain=1.,P=None,dbg=False):
    """ax: alpha of the axolotl, body: alpha of what it can touch"""
    yy,xx=np.mgrid[:H,:W].astype('f4');n=np.zeros((H,W),'f4')
    for l,(x,y,s) in (P or pts(i)).items():n=np.maximum(n,sm(1.45-np.hypot(xx-x,(yy-y))/38.))           # around the palm and the toes only
    a=ax;s=lambda dx,dy:np.roll(np.roll(a,dy,0),dx,1)
    core=G(a,1.3)*1.;tight=G(s(1,3),2.4);wide=G(s(2,6),7.)
    k=1-(1-.42*sm(core*1.2))*(1-.50*sm(tight*1.25))*(1-.34*wide)                                       # the closer to the skin, the darker
    return np.clip(k*n*gain,0,.86)*body
def comp(i,al=None,src='v4_layers',extra=None):
    Y=dict(zip(R.O,pool.map(lambda n:R.rd(n,i),R.O)));D=np.zeros((H,W,3),'f8');out=None
    for n in R.O:
        if n=='axolotl':
            body=Y['actor'][...,3] if Y['actor'][...,3].any() else 0;A=layer(i,Y[n][...,3],body,al);D=D*(1-A[...,None])+A[...,None]*D*np.array([.16,.22,.24]);out=A
        D=D*(1-Y[n][...,3:])+Y[n][...,:3]
    g=R.rd('grain_add',i)-R.rd('grain_sub',i);return np.clip(np.rint((D+g)*255),0,255).astype('u1')[...,::-1],out
if __name__=='__main__':
    o=sys.argv[1];os.makedirs(o,exist_ok=True);g=float(sys.argv[3]) if len(sys.argv)>3 else 1.
    with TP(4) as pool:
        for i in map(int,sys.argv[2].split(',')):
            f,A=comp(i,g);cv2.imwrite(f'{o}/{i:04d}.png',f);v=cv2.imread(f'v4_3p/{i:04d}.png').astype(int);d=np.abs(f.astype(int)-v).max(2);print(i,'layer max %.2f'%A.max(),'changed',int((d>2).sum()),'max',d.max(),pts(i))

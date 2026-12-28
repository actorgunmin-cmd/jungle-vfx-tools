"""pass_tone.py <k> <src pass> <dst pass> <frames> : the approved tone (tone.py grade) put into the QHD pass itself; alpha and shadow untouched"""
import sys,shutil,cv2 as c,numpy as n
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor as TP
sys.argv,A=[sys.argv[0]],sys.argv;sys.path[:0]=['axo5'];import tone as T
k=float(A[1]);S,D=Path(A[2]),Path(A[3]);g0=c.GaussianBlur
class C:                                                       # blurs in tone.py are for 1080 lines
    def __getattr__(s,x):return getattr(c,x)
    def GaussianBlur(s,a,z,r):return g0(a,z,r*4/3)
T.c=C();[(D/x).mkdir(parents=True,exist_ok=True) for x in('rgba','shadow')]
def f(i):
    q=c.imread(str(S/f'rgba/{i:04d}.png'),-1);x=q.astype('f4')/65535;p=T.grade(x[...,:3],x[...,3],k);o=q.copy();m=q[...,3]>0;o[...,:3][m]=n.minimum(n.rint(p.clip(0,1)*65535),65535).astype('u2')[m]
    c.imwrite(str(D/f'rgba/{i:04d}.png'),o,[1 and c.IMWRITE_PNG_COMPRESSION,2]);shutil.copy2(S/f'shadow/{i:04d}.png',D/'shadow')
    M=x[...,3]>.98;Y=lambda z:n.percentile((z[M]@n.float32([.0722,.7152,.2126])),(5,50,95)).round(3) if M.sum()>50 else '-'
    return f'{i} alpha same {bool((o[...,3]==q[...,3]).all())} Y {Y(x[...,:3])} -> {Y(p)}'
with TP(5) as e:print('\n'.join(e.map(f,map(int,A[4].split(',')))))

"""uhd5.py : as qhd5.py up, but 3840x2160. args: <QHD pass> <1080 pass> <1080 frames> <maps> <frames> <out>   (the 1080 picture is enlarged once; the QHD animal is enlarged once by Lanczos)"""
import sys;A=sys.argv;sys.argv=[A[0]];sys.path[:0]=['E:/GreenScreen_3D/AE/early/axo5']
import qhd5 as Q,cv2 as c,numpy as n
from concurrent.futures import ThreadPoolExecutor as TP
Q.scale.S=Q.S=S=(3840,2160);c.setNumThreads(2)
def up(i,src,small,fr,maps,out):
    base=Q.scale.up(c.imread(str(fr/f'{i:04d}.png')));q=Q.kick(Q.rd(src/f'rgba/{i:04d}.png'),i,4/3).clip(0,1);q=Q.lz(q,S).clip(0,1);q[...,:3]=n.minimum(q[...,:3],q[...,3:])
    s=Q.kick(Q.rd(small/f'rgba/{i:04d}.png'),i).clip(0,1);m=n.load(maps/f'{i:04d}.npz');L=lambda x:c.resize(x,S,interpolation=c.INTER_LINEAR);k=(c.dilate((q[...,3]>.002).astype('u1'),n.ones((5,5)))>0)[...,None]
    base=base+255*((q[...,:3]-Q.U(s[...,:3]))*L(m['open'])[...,None]-(q[...,3:]-Q.U(s[...,3])[...,None])*L(m['under']))*k
    out.mkdir(parents=True,exist_ok=True);c.imwrite(str(out/f'{i:04d}.png'),n.rint(base.clip(0,255)*257).astype('u2'),[c.IMWRITE_PNG_COMPRESSION,3]);return f'{i} uhd ok'
a=[Q.Path(x) if Q.Path(x).is_absolute() else Q.R/x for x in A[1:] if not x[0].isdigit()];ids=[int(x) for x in next(y for y in A[1:] if y[0].isdigit()).split(',')]
with TP(3) as p:print('\n'.join(p.map(lambda i:up(i,*a),ids)))

"""QHD (2560x1440) animal pass -> the 1080 comp and back.  CPU only.
qhd5.py down <QHD pass> <1080 pass> <frames>                  premultiplied Lanczos reduction, colour never above alpha
qhd5.py up   <QHD pass> <1080 pass> <1080 frames dir> <maps dir> <frames> <out dir>
   the frame is enlarged exactly as AE/third/uhd/scale.py does it for the film; on top goes only what the QHD animal has more than its own reduced and enlarged copy.
   out = up(F) + (P - up(Ps))*open - (A - up(As))*under      open, under: saved by pov_compA.py from the same comp (what covers the animal, what lies under it)"""
import sys,cv2 as c,numpy as n,os
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor as TP
R=Path('E:/GreenScreen_3D');os.chdir(R/'AE/early');sys.path[:0]=['.',str(R/'AE/third/uhd')]
import povcommon as pc,scale;scale.S=(2560,1440);S=scale.S;c.setNumThreads(3)
rd=lambda p:c.imread(str(p),-1).astype('f4')/65535
def lz(x,s):return n.dstack([n.asarray(Image.fromarray(x[...,k],'F').resize(s,Image.LANCZOS)) for k in range(x.shape[2])])
def reduce(q):
    q=lz(q,(1920,1080)).clip(0,1);q[...,:3]=n.minimum(q[...,:3],q[...,3:]);return q
def down(i,src,dst):
    q,s=rd(src/f'rgba/{i:04d}.png'),rd(src/f'shadow/{i:04d}.png')[...,:3];assert q.shape==(1440,2560,4) and s.shape==(1440,2560,3),(i,q.shape,s.shape)
    for k,v in(('rgba',reduce(q)),('shadow',lz(s,(1920,1080)).clip(0,1))):(dst/k).mkdir(parents=True,exist_ok=True);c.imwrite(str(dst/k/f'{i:04d}.png'),n.rint(v*65535).astype('u2'))
    return f'{i} down ok'
def kick(x,i,f=1.):
    kx,ky=map(float,pc.view_kick(i));return c.warpAffine(x,n.float32([[1,0,kx*f],[0,1,-ky*f]]),(x.shape[1],x.shape[0]),flags=c.INTER_CUBIC,borderMode=c.BORDER_REPLICATE)
U=lambda x:scale.up(x*255)/255
def up(i,src,small,fr,maps,out):
    F=c.imread(str(fr/f'{i:04d}.png'));qp=src/f'rgba/{i:04d}.png';base=scale.up(F);m=maps/f'{i:04d}.npz'
    if qp.exists() and m.exists():
        q=kick(rd(qp),i,4/3).clip(0,1);s=kick(rd(small/f'rgba/{i:04d}.png'),i).clip(0,1);m=n.load(m);L=lambda x:c.resize(x,S,interpolation=c.INTER_LINEAR);k=(c.dilate(q[...,3],n.ones((3,3)))>0)[...,None]
        base=base+255*((q[...,:3]-U(s[...,:3]))*L(m['open'])[...,None]-(q[...,3:]-U(s[...,3])[...,None])*L(m['under']))*k
    out.mkdir(parents=True,exist_ok=True);c.imwrite(str(out/f'{i:04d}.png'),n.rint(base.clip(0,255)*257).astype('u2'),[c.IMWRITE_PNG_COMPRESSION,3]);return f'{i} up ok'
if __name__=='__main__':
    m=sys.argv[1];a=[Path(x) if Path(x).is_absolute() else R/x for x in sys.argv[2:] if not x[0].isdigit()];ids=[int(x) for x in next(y for y in sys.argv[2:] if y[0].isdigit()).split(',')]
    with TP(4) as p:print('\n'.join(p.map(lambda i:down(i,*a) if m=='down' else up(i,*a),ids)))

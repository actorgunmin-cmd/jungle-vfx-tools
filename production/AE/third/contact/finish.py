"""finish.py first last : last step of the third-person picture for the frames that change after the rope fix.
layer sources, first one that exists: v4f_layers (shoulder with the new axolotl, contact, contact_toe) > v4r_layers (rope fix) > v4_layers
writes v4f_layers/contact*, v4f_3p/####.png . A frame where nothing touches and no new layer exists is not written: the table points to v4r_3p"""
import sys;sys.path.insert(0,'contact');import final_contact as F
import json,os,cv2,numpy as np
from shoulder import shoulder
from mblur import mblur
from concurrent.futures import ThreadPoolExecutor as TP
O=json.load(open('v4_layers/_order.json'));k=O.index('axolotl');O2=O[:k]+['contact','axolotl','contact_toe']+O[k+1:]
SW=os.environ.get('SWAPS','sh,sc').split(',')
S=['v4f_layers','v4r_layers','v4_layers'];NEW=[n for n in O if os.path.isdir(f'v4f_layers/{n}')]
def src(n,i):
    for s in S:
        p=f'{s}/{n}/{F.cut(i)}/{i:04d}.png'
        if os.path.exists(p):return p
def rd(n,i):
    p=src(n,i)
    if p is None:raise FileNotFoundError(f'{n} {i}')
    v=cv2.imread(p,-1).astype('f4')/65535;return v[...,[2,1,0,3]] if v.ndim==3 and v.shape[2]==4 else v[...,::-1]
def picture(i,e):
    N=O2+['grain_add','grain_sub'];Y=dict(zip(N,e.map(lambda n:rd(n,i),N)));D=np.zeros((1080,1920,3),'f4')
    for n in O2:
        a=Y[n][...,3:]
        if a.any() or Y[n][...,:3].any():D=D*(1-a)+Y[n][...,:3]
    return np.clip(np.rint((D+Y['grain_add'][...,:3]-Y['grain_sub'][...,:3])*255),0,255).astype('u1')[...,::-1]
if __name__=='__main__':
    os.makedirs('v4f_3p',exist_ok=True)
    with TP(4) as e:
        for i in range(int(sys.argv[1]),int(sys.argv[2])+1):
            if not os.path.exists(f'v4_3p/{i:04d}.png'):continue
            sh=os.path.exists(f'v4f_layers/axolotl/{F.cut(i)}/{i:04d}.png')
            if 99<i<143 and not sh and '--noshoulder' not in sys.argv:print(i,'waits for v4c');continue
            ro=os.path.dirname(src('actor',i)).split('/')[0];ao='v4f_layers' if sh else 'v4_layers'
            z2=F.make(i,act=ro,axo=ao) if not sh else None
            if sh:
                raw=[q for q in (f'contact/{d}_layers/axolotl/{F.cut(i)}/{i:04d}.png' for d in SW) if os.path.exists(q)];assert raw,f'{i}: raw new axolotl layer not found'
                X=cv2.imread(raw[0],-1);R=None
                if 100<=i<=136:
                    R=shoulder(i,X.astype('f4')/65535,F.rd16(f'{ro}/actor/{F.cut(i)}/{i:04d}.png'));z2=[np.zeros((1080,1920,4),'u2') for _ in range(2)]
                    if R:
                        x0,y0,x1,y1=R[0]
                        for k in(1,2):z2[k-1][y0:y1,x0:x1,3]=np.rint(np.clip(R[k],0,1)*65535)
                        X=np.rint(np.clip(mblur(i,R[3]),0,1)*65535).astype("u2")
                    cv2.imwrite(f'v4f_layers/axolotl/{F.cut(i)}/{i:04d}.png',X,[cv2.IMWRITE_PNG_COMPRESSION,3])
                else:z2=F.make(i,act=ro,axo=ao)
            for n,z in zip(('contact','contact_toe'),z2):
                p=f'v4f_layers/{n}/{F.cut(i)}/{i:04d}.png';os.makedirs(os.path.dirname(p),exist_ok=True);cv2.imwrite(p,z,[cv2.IMWRITE_PNG_COMPRESSION,3])
            if F.pts(i) or sh:
                f=picture(i,e);cv2.imwrite(f'v4f_3p/{i:04d}.png',f,[cv2.IMWRITE_PNG_COMPRESSION,2]);v=cv2.imread(f'v4r_3p/{i:04d}.png').astype(int);d=np.abs(f-v).max(2);ys,xs=np.where(d>2);print(i,'changed px',len(ys),'max',d.max(),(xs.min(),ys.min(),xs.max(),ys.max()) if len(ys) else '',flush=True)
            else:print(i,'no contact, v4r frame stays',flush=True)

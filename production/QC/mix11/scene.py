import sys,os,json,csv,time,cv2 as cv,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path('E:/GreenScreen_3D'); P=R/'AE/third';A=R/'AE/early/axo5'
D=R/'QC/mix11'
cv.setNumThreads(1)
def src(k,i):
 cut=0 if i<72 else 100 if i<260 else 288
 p=P/f'v5b/v6/{k}/{i:04d}.png'
 if p.exists():return p
 if k=='actor':return P/f'actorlight10/actor/{cut}/{i:04d}.png'
 return next(P/d/k/str(cut)/f'{i:04d}.png' for d in ('v5b/ov_layers','v4f_layers','v4r_layers','v4_layers') if (P/d/k/str(cut)/f'{i:04d}.png').exists())
od=json.loads((P/'v4_layers/_order.json').read_text());j=od.index('axolotl');od[j:j+1]=['contact','axolotl','contact_toe']
def read(k,i):
 v=cv.imread(str(src(k,i)),-1)
 assert v.shape==(1080,1920,4) and v.dtype==np.uint16,(i,k)
 return v
def write(p,a):
 assert not p.exists(),p
 assert cv.imwrite(str(p),a,[cv.IMWRITE_PNG_COMPRESSION,0])
def clean(i):
 b=0;out=D/'sky';nm=f'{i:04d}.png';q=np.ones((1080,1920),'f')
 for k in od[:4]:
  v=read(k,i).astype('f')/65535;b=b*(1-v[...,3:])+v[:,:,:3]
 for k in od[5:]:
  if src(k,i).stat().st_size==72556 and k not in ('actor','axolotl','axolotl_lens','actor_shadow'):continue
  q*=1-read(k,i)[...,3].astype('f')/65535
 write(out/nm,np.rint(np.dstack((b,q)).clip(0,1)*65535).astype('u2'))
 return i
if __name__=='__main__':
 (D/'sky').mkdir(exist_ok=False)
 with ThreadPoolExecutor(5) as T:
  for i in T.map(clean,[244,251,254,235,218,229,241,246,253,256]+[j for j in range(201,260) if j not in [244,251,254,235,218,229,241,246,253,256]]):
   print(i,flush=True)

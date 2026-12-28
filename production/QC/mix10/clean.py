import cv2 as cv, numpy as np, os,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor as T
cv.setNumThreads(1)
p=Path('AE/early/axo5'); out=Path('QC/mix10/clean')
out.mkdir(parents=True,exist_ok=False)
d=p/'layers_A11/A'; od=json.loads((d/'_order.json').read_text())
def work(i):
 s=np.zeros((1080,1920,3),'f');t=s.copy()
 def rd(k):return cv.imread(str(d/k/f'72/{i:04d}.png'),-1).astype('f')/65535
 for k in od:
  q=rd(k);s*=1-q[...,3:];s+=q[...,:3]
  if 'axolotl_' not in k:t*=1-q[...,3:];t+=q[...,:3]
 grain=rd('grain_add')[:,:,:3]-rd('grain_sub')[:,:,:3]
 s+=grain;t+=grain
 ref=cv.imread(str(p/f'A11/A/{i:04d}.png'))
 err=float(cv.absdiff(ref.astype('f'),s*255).max());assert err<.55,(i,err)
 t=np.clip(t,0,1)
 assert cv.imwrite(str(out/f'{i:04d}.png'),(t*65535).round().astype('u2'),[cv.IMWRITE_PNG_COMPRESSION,0])
 return i,round(err,5)
with T(4) as pool:
 for r in pool.map(work,range(77,96)): print(*r,flush=True)
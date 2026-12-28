"""Real frames only. Line up both muzzle flashes in screen space."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('QC/mix10').resolve()))
import angle2 as o
from angle2 import *
E=R/'QC/mix12'
old=o.cam
take=PchipInterpolator([72,73,74,75,76,78,80,83],[[.47,-449,99],[.452,-428,103],[.408,-382,104],[.345,-317,92],[.272,-240,84],[.132,-106,50],[.045,-29,17],[0,0,0]],axis=0)
def align(i):
 if 72<=i<=83:return take(i)
 return old(i)
o.cam=align
def correction(i,tag,w):
 v=render(i,w);p=E/tag/f'{i:04d}.png'
 assert not p.exists() and cv.imwrite(str(p),v,[cv.IMWRITE_PNG_COMPRESSION,0])
 return p
if __name__=='__main__':
 tag=sys.argv[1];W=int(sys.argv[2]);out=E/tag;out.mkdir(exist_ok=False)
 size='2.5K' if W==2560 else '4K'
 def get(v):
  return list(csv.DictReader(open(U/f'Jungle_Mix_v{v}_{size}_src.csv')))
 base=get(11);older=get(10)
 def patch(i):
  row=base[i].copy()
  if 67<=i<=82:
   row.update(older[i]);row['src_time']=i
   if 72<=i<=82:
    p=correction(i,tag,W)
    row['path']=p.as_posix();row['sha1']=hashlib.sha1(p.read_bytes()).hexdigest()
  assert int(row['frame'])==float(row['src_time'])==i
  return row
 with ThreadPoolExecutor(4) as e:rows=list(e.map(patch,range(360)))
 with open(U/f'Jungle_Mix_v12_{size}_src.csv','x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
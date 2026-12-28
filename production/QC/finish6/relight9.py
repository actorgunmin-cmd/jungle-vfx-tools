"""Composite ONLY the signed change in the premultiplied actor light.
Under 'over', for invariant alpha the contribution is dRGB * product(transmittance above).
Use the exact v6 per-frame order/overrides, including contact mattes, fur occlusion and the sealed shadow.
Read each finished 16-bit scene directly, never a movie. All new output isolated under v8.
"""
import os,sys,hashlib,csv,cv2 as cv,numpy as np,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path('E:/GreenScreen_3D/AE/third')
os.chdir(root);sys.path.insert(0,'v5b')
os.environ['V6']='1'
args=sys.argv[1:]
import beauty as B
K=B.K
cv.setNumThreads(1)
old=Path('v5b/v6');new=Path('v5b/v9')
prior={int(r['frame']):r for r in csv.DictReader(open('actorlight7/frames.csv'))}
import shape10
res={}
def read(p,digest=None):
 b=Path(p).read_bytes()
 if digest:assert hashlib.sha1(b).hexdigest()==digest,p
 q=cv.imdecode(np.frombuffer(b,'u1'),-1);assert q is not None,p
 return q
def layer(i,n):
 p=old/n/f'{i:04d}.png'
 if not p.is_file():p=K.src(n,i)
 assert p,(i,n)
 a=read(p);assert a.shape==(1080,1920,4) and a.dtype==np.uint16,(i,n,a.shape)
 return a[:,:,3]
def run(i):
 import threading
 rec=shape10.bake(i,'actorlight10',1.12)
 res[i]={'file':rec[1],'sha1':rec[2]}
 a=read(K.src('actor',i),prior[i]['sha1']);b=read(res[i]['file'],res[i]['sha1'])
 assert np.array_equal(a[...,3],b[...,3]) and a.shape==(1080,1920,4) and b.dtype==np.uint16
 d=cv.subtract(b[:,:,:3],a[:,:,:3],dtype=cv.CV_32F)
 r=cv.boundingRect((np.max(np.abs(d),axis=2)>0).astype('u1'))
 x,y,w,h=r
 x0,y0=max(0,x//3*3-6),max(0,y//3*3-6)
 x1,y1=min(1920,((x+w+2)//3)*3+6),min(1080,((y+h+2)//3)*3+6)
 box=np.s_[y0:y1,x0:x1]
 delta=d[box].copy()
 vis=np.ones(delta.shape[:2],np.float32)
 for n in K.O2[K.O2.index('actor')+1:]:
  af=layer(i,n)[box]
  if af.any():vis*=1-af.astype('f')/65535
 delta*=vis[...,None]
 stats=[]
 for folder,fac in ([('3p',1)] if 323<=i<=330 else [('qhd',4/3),('uhd',2)]):
  p=new/folder/f'{i:04d}.png';p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists()
  f=read(old/folder/p.name)
  assert f.shape==(round(fac*1080),round(fac*1920),3) and f.dtype==(np.uint8 if fac==1 else np.uint16)
  # Low-frequency light only. Linear sampling is bounded at the silhouettes and preserves zeros at solid occlusions.
  roi=f[round(y0*fac):round(y1*fac),round(x0*fac):round(x1*fac)]
  if fac==1:d1=delta*(1/257)
  else:d1=cv.resize(delta,(roi.shape[1],roi.shape[0]),interpolation=cv.INTER_LINEAR)
  vals=cv.add(roi,d1,dtype=cv.CV_32F)
  lim=255 if fac==1 else 65535
  stats+= [int(np.count_nonzero(vals<-.5)),int(np.count_nonzero(vals>lim+.5)),round(float(np.max(np.abs(d1)))*255/lim,3)]
  roi[:]=np.rint(np.clip(vals,0,lim)).astype(roi.dtype)
  tmp=p.with_suffix('.writing.png');assert not tmp.exists()
  assert cv.imwrite(str(tmp),f,[cv.IMWRITE_PNG_COMPRESSION,0]);tmp.rename(p)
  del d1,roi,vals,f
 return [i,stats,rec]
if __name__=='__main__':
 tag,which,n=args;start=time.time()
 ids=([*range(36,72),*range(147,167),*range(200,219)]+[i for i in sorted(prior) if not (36<=i<=71 or 147<=i<=166 or 200<=i<=218)]) if which=='all' else list(map(int,which.split(',')))
 if which=='all':assert len(ids)==304
 Path('actorlight10').mkdir(exist_ok=False)
 af=open('actorlight10/frames.csv','x',newline='');aw=csv.writer(af);aw.writerow(['frame','file','sha1','old_p15','old_median','old_p90','new_p15','new_median','new_p90'])
 new.mkdir(exist_ok=True)
 ids=[i for i in ids if not all((new/k/f'{i:04d}.png').exists() for k in (['3p'] if 323<=i<=330 else ['qhd','uhd']))]
 with (new/(tag+'.csv')).open('x',newline='') as f,ThreadPoolExecutor(int(n)) as pool:
  wr=csv.writer(f)
  for j,v in enumerate(pool.map(run,ids)):
   wr.writerow([v[0]]+v[1]);f.flush();aw.writerow(v[2]);af.flush()
   if len(ids)<20 or j%10==0 or j==len(ids)-1:print(j+1,len(ids),v[0],round(time.time()-start,1),flush=True)

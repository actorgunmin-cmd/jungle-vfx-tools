import csv,sys,os,hashlib
from angle2 import P,U,D,edited,SOURCES
from pathlib import Path
size=sys.argv[1];key='qhd' if size=='2.5K' else 'uhd'
name='Jungle_Mix_v10_'+size
log=U/(name+'_src.csv')
with open(log,'x',newline='') as f:
 w=csv.writer(f);w.writerow(['frame','path','source','sha1','film_frame','original','axo_flight'])
 for i in range(360):
  q=SOURCES[size][i];r=q['path'];h=q['sha1'];p=P/r
  if i in edited:
   p=D/key/f'{i:04d}.png'
   r=p.resolve().as_posix()
   h=hashlib.sha1(p.read_bytes()).hexdigest()
  w.writerow([i,r,q['kind'],h,i,q['path'],i-6 if 83<=i<=99 else ''])
print(log,flush=True)

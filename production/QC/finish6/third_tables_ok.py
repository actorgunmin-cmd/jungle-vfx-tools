"""Separate active shots only. The film frame is recorded in the fifth column."""
import csv,sys,hashlib,struct
from pathlib import Path
role,version,size,name=sys.argv[1:]
rows=list(csv.reader(open('Jungle_15s_'+'v8'+'_'+size+'_table.csv',newline='')))[1:]
assert [int(r[0]) for r in rows]==list(range(360))
f1=[*range(72,100),*range(260,288)]
f3=[*range(72),*range(100,260),*range(288,360)]
chosen={'1P':f1,'3P':f3}[role]
with open(name+'_src.csv','x',newline='') as f:
 w=csv.writer(f);w.writerow(['frame','path','kind','sha1','film_frame'])
 for j,i in enumerate(chosen):
  r=rows[i];assert (r[2] in ('A11','B12'))==(role=='1P') and Path(r[1]).name==f'{i:04d}.png'
  p=Path(r[1].replace('v5b/v8','v5b/v9'))
  b=(Path('..')/p).read_bytes()
  sz=(1920,1080) if 323<=i<=330 else (2560,1440) if size=='2.5K' else (3840,2160)
  assert struct.unpack('>II',b[16:24])==sz and b[-8:]==bytes.fromhex('49454e44ae426082')
  assert b[24]==(8 if sz[0]==1920 else 16)
  dig=hashlib.sha1(b).hexdigest();assert (dig==r[3])==(i==259),i # actor fully occluded by the lens pass at f259
  w.writerow([j,p.as_posix(),r[2].replace('v8','v9'),dig,i])
print(role,version,size,len(chosen),'frames',flush=True)

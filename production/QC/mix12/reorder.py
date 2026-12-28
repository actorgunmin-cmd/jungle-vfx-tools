from pathlib import Path
import sys, csv
for size in ('2.5K','4K'):
 data=list(csv.DictReader(open(f'Jungle_Mix_v12_{size}_src.csv')))
 assert [int(r['frame']) for r in data]==list(range(360))
 for tag,idx in [('POVFirst',list(range(72,360))+list(range(72))),('Reverse',list(range(359,-1,-1)))]:
  with open(f'Jungle_{tag}_{size}_src.csv','x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader()
   for i,j in enumerate(idx):
    r=data[j].copy();r['frame']=i;assert int(r['film_frame'])==j
    w.writerow(r)
"""hand_all.py <A|B> <frames> <g> <name> [layer root 1080 root]: new folders axo5/layers_<name>, axo5/<name>, axo5/maps_<name>"""
import sys,shutil;A=sys.argv;sys.path[:0]=['axo5'];import hand as H;from hand import *
from concurrent.futures import ProcessPoolExecutor as PP
s,fr,g,N=A[1],[int(x) for x in A[2].split(',')],float(A[3]),A[4]
if len(A)>5:SRC[s]=(Path(A[5]),SRC[s][1],Path(A[6]),SRC[s][3])
D,off,F,_=SRC[s];LD=E/f'axo5/layers_{N}/{s}';OD=E/f'axo5/{N}/{s}'
def nopov(i,h):
    z=0
    for k in json.load(open(D/'_order.json')):
        p=D/k/str(off)/f'{i:04d}.png'
        if k=='axolotl_pov' or not p.exists():continue
        v=(h/65535).astype('f4') if k=='hands_gun' and h is not None else rd(p);z=z*(1-v[...,3:])+v[...,:3]
    return z
def job(i):
    c.setNumThreads(2);new,z=frame(s,i,g);old=c.imread(str(F/f'{i:04d}.png'));m=mask(s,i);d=(z!=old).any(2);off_=int((d&(m<=.001)).sum())
    for k in [x.name for x in D.iterdir() if x.is_dir() and x.name!='_meta']:
        p=D/k/str(off)/f'{i:04d}.png';q=LD/k/str(off)/p.name
        if p.exists():
            q.parent.mkdir(parents=True,exist_ok=True)
            if k=='hands_gun' and d.any():assert c.imwrite(str(q),new)
            else:shutil.copy2(p,q)
    j=D/f'_meta/{i:04d}.json'
    if j.exists():(LD/'_meta').mkdir(exist_ok=True);shutil.copy2(j,LD/'_meta')
    OD.mkdir(parents=True,exist_ok=True);q=OD/f'{i:04d}.png'
    if d.any():c.imwrite(str(q),z)
    else:shutil.copy2(F/q.name,q)
    M=E/f'axo5/maps_A10t/{i:04d}.npz'
    if s=='A' and M.exists():
        x=dict(n.load(M))
        if d.any():x['under']=x['under']+(nopov(i,new)-nopov(i,None)).astype('f4')
        (E/f'axo5/maps_{N}').mkdir(exist_ok=True);n.savez(E/f'axo5/maps_{N}/{i:04d}.npz',**x)
    return f'{i} skin px changed {int(d.sum())} off skin {off_}'
if __name__=='__main__':
    LD.mkdir(parents=True,exist_ok=True);shutil.copy2(D/'_order.json',LD)
    with PP(4) as e:print('\n'.join(e.map(job,fr)))

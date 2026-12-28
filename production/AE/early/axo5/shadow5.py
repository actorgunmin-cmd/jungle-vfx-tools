"""shadow5.py <1080 pass> <frames> : replaces only <pass>/shadow (the delivered one is kept as shadow_in).  Built from the animal's own silhouette on match1's hand and gun:
a tight contact core under its edge, a wider soft part further off, both let some of its mint light through, so the skin and steel next to it do not go flat grey"""
import sys,cv2 as c,numpy as n,os
from pathlib import Path
R=Path('E:/GreenScreen_3D');os.chdir(R/'AE/early');sys.path.insert(0,'.');import povcommon as pc
rd=lambda p:c.imread(str(p),-1).astype('f4')/65535;D=R/sys.argv[1];W,H=1920,1080
if not (D/'shadow_in').exists():(D/'shadow').rename(D/'shadow_in');(D/'shadow').mkdir()
for i in map(int,sys.argv[2].split(',')):
    a=rd(D/f'rgba/{i:04d}.png')[...,3];g=rd(f'match1_layers/A/hands_gun/72/{i:04d}.png')[...,3];kx,ky=map(float,pc.view_kick(i))
    g=c.warpAffine(g,n.float32([[1,0,-kx],[0,1,ky]]),(W,H),borderMode=c.BORDER_REPLICATE)
    P=200;b=c.copyMakeBorder(a,P,P,P,P,c.BORDER_REPLICATE);f=lambda dx,dy,s:c.GaussianBlur(c.warpAffine(b,n.float32([[1,0,dx],[0,1,dy]]),(W+2*P,H+2*P),borderMode=c.BORDER_REPLICATE),(0,0),s)[P:-P,P:-P]
    wide,core=f(-18,34,26),f(-5,11,8);k=[n.clip((1-.30*t*wide*g)*(1-.30*t*core*g),0,1) for t in(.86,.78,1.)]      # B G R: least dark in green
    c.imwrite(str(D/f'shadow/{i:04d}.png'),n.rint(n.dstack(k)*65535).astype('u2'));print(i,'shadow',round(1-float(min(x.min() for x in k)),2))

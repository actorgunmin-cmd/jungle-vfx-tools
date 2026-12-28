from scene import *
from hashlib import sha1
cam=list(csv.DictReader((R/'Raid/bridge.csv').open()))
def ship(i):
    # The bow enters camera right, the same sector of the set where the actor aims. Carry it round to the return at 288.
    j=i+28
    poss=cam[j];x=float(poss['x'])
    tx=2240-22.6*(i-232)
    sc=.88+.0048*(i-232)
    rgba=cv.imread(str(R/f'Raid/bridge/{j:04d}.png'),-1).astype('f')/255
    a=rgba[...,3:];sky=np.linspace(0,1,1080,dtype='f')[:,None,None];blocking=np.minimum(1,sky*6.8);a=a*blocking*blocking*(3-2*blocking);rgb=rgba[...,:3]
    # The amber light of the gun ports is preserved through the blue atmosphere.
    amber=np.clip((rgb[...,2:3]-rgb[...,0:1])/.29,0,1)*np.clip((rgb[...,2:3]-.15)/.42,0,1)
    lit=(rgb*np.float32([.54,.44,.41])+np.float32([.068,.036,.009])+amber*np.float32([.035,.113,.255]))
    t=np.dstack((a*lit,a));m=np.float32([[sc,0,tx-x*sc],[0,sc,117]])
    z=cv.warpAffine(t,m,(1920,1080),flags=cv.INTER_LINEAR)
    z=cv.GaussianBlur(z,(0,0),2.5)
    # Keep the bow behind the near wall of dark leaves and the new model behind the foreground elements.
    return z
def delta(i):
    v=cv.imread(str(D/f'sky/{i:04d}.png'),-1).astype('f')/65535
    a=v[...,3:];bg=v[:,:,:3]
    old=read('ship',i).astype('f')/65535
    diff=old[...,3:]*bg-old[...,:3]
    if 232<=i<=258:
        n=ship(i)
        diff+=n[:,:,:3]-n[...,3:]*bg
    return diff*a
def change(i,sz,preview=False):
    src=P/f'v5b/v9/{sz}/{i:04d}.png';orig=cv.imread(str(src),-1)
    if preview:orig=cv.resize(orig,(960,540),interpolation=cv.INTER_AREA)
    h,w=orig.shape[:2]
    d=cv.resize(delta(i),(w,h),interpolation=cv.INTER_LINEAR)
    out=cv.add(orig,d*65535,dtype=cv.CV_16U)
    if preview:return out
    return out

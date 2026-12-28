"""VideoMaMa edge refinement and straight alpha plate export. Run after matte.py."""
import cv2 as cv,numpy as np,sys,csv,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from matte import d,video,disk
cv.setNumThreads(1)
def clamp(x):return np.clip(x,0.,1.)
def smooth(x):
    x=clamp(x);return x*x*(3-2*x)
def dist(m):
    return cv.distanceTransform(m.astype('uint8'),cv.DIST_L2,3)
def clean(f,i):
    raw=cv.imread(str(d/f'raw/{i:04d}.png'),-1)
    assert raw.shape==f.shape[:2] and raw.dtype==np.uint16
    guide=cv.imread(str(d/f'guide/{i:04d}.png'),0)
    mask=guide>0
    a=raw.astype('float32')/65535
    b,g,r=cv.split(f.astype('float32'))
    chroma=g-np.maximum(b,r)
    # Estimate the spatially varying screen excess away from the moving silhouette.
    w=((a<.015)&(chroma>55)&(guide==0)).astype('float32')
    def low(x):return cv.GaussianBlur(cv.resize(x,(160,90),interpolation=cv.INTER_AREA),(0,0),2.8)
    sw=low(w)
    ref=cv.resize((low(chroma*w)+1.4)/(sw+.01),(1920,1080)).clip(70,205)
    # Chroma gives sub-pixel edges in the plate, temporal matte keeps low-contrast blur.
    k=clamp(1.-(chroma-4.)/np.maximum(ref-8,1))
    inside=dist(mask)
    outside=dist(~mask)
    core=smooth((inside-2)/5)
    model=clamp((a-.009)/.986)
    # Trust the plate most for narrow sharp silhouettes, use VideoMaMa as the prior.
    refined=clamp(.49*model+.51*k)
    refined=np.minimum(refined,np.maximum(k*1.42,model**3*.84))
    refined=np.maximum(refined,np.minimum(k,model*1.7))
    refined=np.maximum(refined,core)
    refined*=np.maximum(smooth((model-.004)/.14),smooth((5-outside)/5))
    refined*=np.maximum(smooth((model-.05)/.57),smooth((22-outside)/15))
    # Let full-resolution screen green cut through narrow prop slots;
    # white-green fiducial tape and colored LEDs have very different chromaticity.
    screen_green=chroma/np.maximum(75.,g)
    hole=smooth((screen_green-.22)/.38)*smooth((g-70.)/60.)*smooth((chroma-33.)/38.)
    refined=np.minimum(refined,1.-hole)
    # Suppress distant residual rig lines and isolated diffusion ghosts.
    rp=d.parent/f'RigQA/exclude/{i:04d}.png'
    if rp.is_file():
        m=cv.imread(str(rp),0)
        refined[(m>0)&(~mask)]=0
    bp=d.parent/f'RigQA/blur_alpha/{i:04d}.png'
    if bp.exists():
        extra=cv.imread(str(bp),0).astype('float32')/255.
        if i==140:
            x=np.arange(728,854)
            cen=np.rint(702-.617*(x-691)).astype(int)
            for dy in range(-12,13):
                y=cen+dy
                w=(dy+13)/26.
                mix=smooth((13-abs(dy))/5)*smooth(extra[y,x]/.09)
                for ch in (b,g,r,refined):
                    ch[y,x]=ch[y,x]*(1-mix)+((1-w)*ch[cen-13,x]+w*ch[cen+13,x])*mix
        refined=np.maximum(extra,refined)
    tp=d.parent/f'RigQA/tape_min/{i:04d}.png'
    if tp.exists():refined=np.maximum(refined,cv.imread(str(tp),0).astype('float32')/255.)
    refined[refined<.004]=0
    refined[refined>.997]=1
    # Despill in straight color. Avoid darkening opaque skin and the warm rope.
    spill=np.maximum(0.,g-(.62*b+.38*r+2))
    g-=spill
    b+=spill*.044
    r+=spill*.068
    rgb=cv.merge((b,g,r))
    # Extend unpolluted near-opaque edge colors into subpixel motion blur.
    weight=smooth((refined-.67)/.26)
    def blur(x):return cv.GaussianBlur(x,(17,17),4)
    denom=blur(weight)
    sample=blur(rgb*weight[...,None])/np.maximum(denom,.0001)[...,None]
    mix=(.85*(1-refined)*smooth(denom/.11))[...,None]
    rgb+=mix*(sample-rgb)
    rgb[refined==0]=0
    return refined, rgb.clip(0,255),a,mask
def save(i,f,preview=False):
    v,rgb,a,m=clean(f,i)
    q=np.rint(v*65535).astype('uint16')
    p=np.empty((*q.shape,4),np.uint8);p[:,:,:3]=np.rint(rgb).astype(np.uint8);p[:,:,3]=np.rint(v*255).astype('uint8')
    if not preview:
        assert cv.imwrite(str(d/f'alpha/{i:04d}.png'),q,[cv.IMWRITE_PNG_COMPRESSION,3])
        assert cv.imwrite(str(d/f'rgba/{i:04d}.png'),p,[cv.IMWRITE_PNG_COMPRESSION,2])
    if preview or i%12==0:
        bg=np.full(f.shape,(84,56,32),np.float32);bg[:,960:]=(163,169,175)
        qc=np.rint(rgb*v[...,None]+bg*(1-v[...,None])).astype(np.uint8)
        cv.imwrite(str(d/f'qc/{i:04d}.jpg'),qc,[cv.IMWRITE_JPEG_QUALITY,96])
    return [i,float(v.mean()),float(a.mean()),float(m.mean()),int(((v>.01)&(v<.99)).sum()),int((v>.5).sum())]
def process(first,last,preview=False):
    cap=cv.VideoCapture(str(video))
    cap.set(1,first)
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for start in range(first,last,8):
            work=[]
            for i in range(start,min(last,start+8)):
                ok,f=cap.read(); assert ok
                work.append(pool.submit(save,i,f,preview))
            rows.extend(x.result() for x in work)
            print(start,rows[-1],flush=True)
    with open(d/f'qc/stats_{first:04d}_{last:04d}.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['frame','alpha','raw','guide','partial','opaque50'])
        w.writerows(rows)
if __name__=='__main__': process(int(sys.argv[1]),int(sys.argv[2]),'preview' in sys.argv)

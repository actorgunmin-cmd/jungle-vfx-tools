"""Conservative per-frame garbage mattes for the two stands behind set.
Usage: python RigQA/rig_exclusions.py, optionally pass INPUT OUTPUT.
Coordinates: zero-based, native 1920 x 1080; white = discard, black = untouched.
"""
from pathlib import Path
import sys
import numpy as np
import cv2 as cv
ROOT=Path(__file__).resolve().parent
anchors=np.array([
[10,242,638,293],[24,235,649,286],[45,232,670,278],[58,229,684,275],
[67,228,690,274],[75,227,700,273],[66,227,687,273],[89,225,705,267],
[122,225,724,268],[142,225,736,265],[181,223,753,261],[208,219,784,252],
[227,221,817,252],[227,227,817,257],[229,234,790,261],[234,235,795,262],
[173,233,762,264],[125,231,704,263],[62,226,665,263],[24,224,640,257],
[-28,215,608,258],[-69,216,535,249],[-143,217,455,249],[-190,211,417,245],
[-227,211,379,242],[-208,201,401,237],[-193,191,412,222],[-204,179,403,212],
[-149,169,461,211],[-62,169,545,208],[-50,157,605,205],[49,158,672,195],
[28,154,674,196],[-58,154,583,193],[-95,154,534,190],[-127,154,503,193],
[-141,154,482,193]],dtype=np.float32)
def ellipse(n): return cv.getStructuringElement(cv.MORPH_ELLIPSE,(n,n))
def exclusion(img,i):
    if img.shape!=(1080,1920,3):raise ValueError(img.shape)
    t=i/10; k=int(t)
    x,y,u,v=np.rint((anchors[k]*(1-t+k)+anchors[k+1]*(t-k))*3).astype(int)
    roi=np.zeros(img.shape[:2],np.uint8)
    # gates wider than hand-tracked locations to allow rapid pans and lens distortion
    for p,q,r,h in [(x,y,365,-221),(u,v,-577,-230)]:
        cv.line(roi,(p,q),(p,q+750),255,182)
        cv.line(roi,(p,q),(p+r,q+h),255,154)
    b,g,r=cv.split(img)
    exc=cv.subtract(g,cv.addWeighted(b,.5,r,.5,0))
    screen=cv.dilate(exc,np.ones((57,57),np.uint8))
    # Avoid large colored spill edges and near-white tape.
    fg=cv.compare(exc,cv.convertScaleAbs(np.maximum(screen,72),alpha=.76),cv.CMP_LT)
    # Recover thick silhouettes; protect narrow extending objects still adjacent.
    fat=cv.morphologyEx(fg,cv.MORPH_OPEN,ellipse(29))
    n,l,stats,_=cv.connectedComponentsWithStats(fat)
    keep=np.where(stats[:,4]>3000,255,0).astype(np.uint8);keep[0]=0
    body=cv.dilate(keep[l],ellipse(31))
    # Narrow rig components usually form a long connected line after cutting the plate away.
    thin=fg & roi & ~body
    n,l,stats,_=cv.connectedComponentsWithStats(thin)
    keep=np.zeros(n,np.uint8)
    for j in range(1,n):
        a,b,w,h,s=map(int,stats[j])
        if s<100 or max(w,h)<32:continue
        region=(l[b:b+h,a:a+w]==j)
        yy,xx=np.where(region)
        xx+=a; yy+=b
        def evidence(dx,dy):
            e=dx*xx+dy*yy
            e=e-e.min()
            hist=np.bincount(np.rint(e).astype(int))
            return np.convolve(hist,np.ones(15),'full').max()/s
        if w>h:
            slope=0.61 if a+w*.5<(x+u)*.5 else -0.391
            if evidence(slope,1)>.68 and w>=48 and .02 < h/w < 1:keep[j]=255
        elif h>2*w and evidence(1,-.01)>.65:keep[j]=255
        # elbow of two long, connected rods
        if w>60 and h>80 and s/(w*h)<.31:
            score=evidence(1,-.01)+evidence(0.61 if a+w*.5<(x+u)*.5 else -0.391,1)
            if score>.53:keep[j]=255
    out=cv.dilate(keep[l],ellipse(13)) & ~body
    # Hand-reviewed guard regions. Never suppress orange front scope or hanging tabs.
    guards={168:(465,520,535,625),169:(435,520,505,635),192:(20,710,65,742),315:(1710,510,1780,570)}
    if i in guards:
        a,b,c,d=guards[i]
        out[b:d,a:c]=0
    # f238?242 the interrupted pole appears in a slit of the fast-swinging prop.
    # Explicit protected cutouts: coordinates relative to x1050 y660.
    slits={
        238:[[(57,27),(124,27),(124,171),(98,171),(89,95),(61,82)],[(91,346),(120,346),(120,419),(57,419),(57,394),(92,390)]],
        239:[[(83,103),(109,103),(109,120),(83,120)],[(88,367),(110,367),(110,419),(48,419),(48,393),(88,390)]],
        240:[[(80,385),(105,385),(105,419),(40,419),(40,393),(80,390)]],
        241:[[(74,351),(104,351),(104,419),(36,419),(36,390),(74,385)]],
        242:[[(70,312),(100,312),(100,419),(32,419),(32,385),(70,382)]]}
    for shape in slits.get(i,[]):
        cv.fillPoly(out,[np.array(shape,np.int32)+[1050,660]],255)
    return out
if __name__=='__main__':
    cv.setNumThreads(2)
    v=cv.VideoCapture(str(sys.argv[1] if len(sys.argv)>1 else ROOT.parent/'Rope_Action_1080p_15s.mp4'))
    out=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'exclude'
    out.mkdir(parents=True,exist_ok=True)
    counts=[]
    for i in range(360):
        ok,f=v.read()
        if not ok: raise IOError(f'No frame {i}')
        m=exclusion(f,i)
        counts.append(cv.countNonZero(m))
        assert cv.imwrite(str(out/f'{i:04d}.png'),m,[cv.IMWRITE_PNG_COMPRESSION,4])
    print('frames, min, mean, max',len(counts),min(counts),np.mean(counts),max(counts))

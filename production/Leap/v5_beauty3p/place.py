"""place.py : f259 자세를 넓게 렌더한 그림(test/over/0259.npy)을 1인칭 합성이 준 경로대로 f260~262 에 놓고 이동 블러를 넣음 -> final/rgba/0260~0262.png (2560x1440, straight 16bit)"""
import numpy as np,cv2 as cv,json,os
from scipy.interpolate import PchipInterpolator as PI
import sys; sys.argv=['out5.py','x','x']; ns={}; s=open('out5.py',encoding='utf8').read(); exec(s[:s.index('def one(i)')],ns); tone=ns['tone']
N=np.load('test/over/0259.npy').astype('f')[:,:,[2,1,0,3]]; wx,wy=json.load(open('test/over/0259.json'))['win'][:2]; a=N[...,3:].clip(0,1); Q=np.dstack((tone(np.maximum(N[...,:3],0)/np.maximum(a,1e-4))*a,a)).astype('f'); d=4/3
KK={259:(868.,262.,1.),260:(395.,520.,1.06),261:(-330.,1010.,1.13),262:(-1010.,1560.,1.20),263:(-1700.,2100.,1.26)}; K=sorted(KK); P=[PI(K,[KK[k][c] for k in K]) for c in range(3)]; W,H=2560,1440
def make(i,sh=.17,n=21,sig=4.):
    acc=0
    for t in np.linspace(i-sh,i+sh,n):
        x,y,k=(float(p(max(259,t))) for p in P); acc=acc+cv.warpAffine(Q,np.float32([[k,0,d*(x+k*(wx-868))],[0,k,d*(y+k*(wy-262))]]),(W+240,H+240),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT) if 0 else acc+cv.warpAffine(Q,np.float32([[k,0,d*(x+k*(wx-868))+120],[0,k,d*(y+k*(wy-262))+120]]),(W+240,H+240),flags=cv.INTER_LINEAR)
    q=acc/n; q=cv.GaussianBlur(q,(0,0),sig*d) if sig else q; return q[120:-120,120:-120]
os.makedirs('final/rgba',exist_ok=True)
for i in(260,261,262):
    q=make(i).clip(0,1); al=q[...,3:]; C=np.dstack((np.where(al>1e-4,q[...,:3]/np.maximum(al,1e-4),0),al)).clip(0,1); t=f'final/rgba/tmp_{i:04d}.png'; assert cv.imwrite(t,(C*65535+.5).astype('u2'),[cv.IMWRITE_PNG_COMPRESSION,2]); os.replace(t,f'final/rgba/{i:04d}.png'); print(i,al.mean())
if os.path.exists('final/rgba/0259.png'):      # 이어짐 확인: 같은 자세를 f259 자리에 놓은 것과 진짜 f259
    r=cv.imread('final/rgba/0259.png',-1).astype('f')/65535; r=r[...,:3]*r[...,3:]; m=make(259,0,1,0)[...,:3]; s=lambda z:cv.resize(z,(960,540),interpolation=3); f=lambda i:(lambda z:z[...,:3]*z[...,3:])(cv.imread(f'final/rgba/{i:04d}.png',-1).astype('f')/65535)
    cv.imwrite('proof/b3.jpg',(np.vstack([np.hstack([s(r),s(m)]),np.hstack([s(f(258)),s(f(260))]),np.hstack([s(f(261)),s(f(262))])])*255).clip(0,255).astype('u1')); print('f259 차이',np.abs(r-m).mean()*255)

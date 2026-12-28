"""out5.py <raw> <out> frames... : 날 렌더(2560x1440 선형) -> 납품 rgba 16비트 straight. 몸 바깥 옅은 빛무리는 승인본 glow 층에서 가져와 약하게. MODE=film 이면 화면에 얹은 비교 그림도 proof/film_<out이름>"""
import sys,os,json,numpy as np,cv2 as cv
from concurrent.futures import ThreadPoolExecutor
G='E:/GreenScreen_3D/'; raw,out=sys.argv[1:3]; F=list(map(int,sys.argv[3:])); W,H=2560,1440; cv.setNumThreads(2)
def olddir(i):
    if i>=347: return G+'Ride/end_v4/wink_alt/out1080'
    if i>=330: return G+'Ride/end_v4/out1080'
    return G+'Leap/'+('v4c' if 100<=i<=142 else 'v4_scopefix' if 177<=i<=213 else 'v4')+'/out1080'
def tone(q):      # 승인된 1인칭 톤(view5.py)과 같은 곡선
    L=q.max(2,keepdims=True); q=q*np.where(L>.42,.42+.50*(1-np.exp(-(L-.42)/.50)),L)/np.maximum(L,1e-5); return np.where(q<.0031308,12.92*q,1.055*np.power(np.maximum(q,1e-8),1/2.4)-.055).clip(0,1)
def rd(p):
    v=cv.imread(p,-1); assert v is not None,p; return v.astype('f')/(65535 if v.dtype==np.uint16 else 255)
FG=np.float32([.90,.93,.94]); FS,FC,FP=1.17,.55,.50
def fly(i,_):
    r=raw+'/fly'; N=np.load(f'{r}/{i:04d}.npy').astype('f')[:,:,[2,1,0,3]]; x,y=json.load(open(f'{r}/{i:04d}.json'))['origin']; h,w=min(N.shape[0],H-y),min(N.shape[1],W-x); N=N[:h,:w]; al=N[...,3:].clip(0,1); q=np.maximum(N[...,:3],0)/np.maximum(al,1e-4); L=q.max(2,keepdims=True); q=q*np.where(L>.42,.42+.43*(1-np.exp(-(L-.42)/.43)),L)/np.maximum(L,1e-5)
    c=np.where(q<.0031308,12.92*q,1.055*np.power(np.maximum(q,1e-8),1/2.4)-.055)*np.float32([1.01,.985,1.05]); c=c+.04*np.maximum(0,c-.3); c=c-.26*np.maximum(0,c-.795)
    c0=np.maximum(c,1e-3); g0=c0.mean(2,keepdims=True); c1=np.clip(g0+FS*(c0-g0),.004,1); m=c1.max(2,keepdims=True); c1=c1*(m/FP)**np.where(m<FP,FC,0.)*FG; m=c1.max(2,keepdims=True); c1=c1*np.where(m>.52,.52+.62*(m-.52),m)/np.maximum(m,1e-4); c=c*np.clip(c1/c0,.12,1.5)
    P=np.zeros((H,W,4),'f'); P[y:y+h,x:x+w]=np.dstack((c.clip(0,1)*al,al)); return P
def make(i):
    N=np.load(f'{raw}/{i:04d}.npy').astype('f')[:,:,[2,1,0,3]]; x,y=json.load(open(f'{raw}/{i:04d}.json'))['origin']; P=np.zeros((H,W,4),'f'); h,w=min(N.shape[0],H-y),min(N.shape[1],W-x); N=N[:h,:w]; al=N[...,3:].clip(0,1); P[y:y+h,x:x+w]=np.dstack((tone(np.maximum(N[...,:3],0)/np.maximum(al,1e-4))*al,al))
    if i>=330: P=P+fly(i,1)      # 나비는 승인된 색 그대로 (layers_end.py 의 나비 보정)
    if HK<=0: return P
    g,b=rd(olddir(i)+f'/glow/{i:04d}.png'),rd(olddir(i)+f'/body/{i:04d}.png')[...,3]; w_=(b<.02).astype('f'); bl=lambda z:cv.GaussianBlur(z,(0,0),5); d=np.maximum(bl(w_),1e-4)[...,None]; I=bl(g*w_[...,None])/d; w_=w_[...,None]; h_=cv.resize(g*w_+I*(1-w_),(W,H),interpolation=cv.INTER_LINEAR)*np.float32([HK,HK,HK,1.]); return P+(1-P[...,3:])*h_
HK=float(os.environ.get('HK','0'))      # 몸 바깥 빛무리 색 세기. 0 이면 알파까지 없앰
def one(i):
    P=make(i); a=P[...,3:]; C=np.dstack((np.where(a>1e-4,P[...,:3]/np.maximum(a,1e-4),0),a)).clip(0,1); os.makedirs(out,exist_ok=True); t=f'{out}/tmp_{i:04d}.png'; assert cv.imwrite(t,(C*65535+.5).astype('u2'),[cv.IMWRITE_PNG_COMPRESSION,2]); os.replace(t,f'{out}/{i:04d}.png')
    v=P[a[...,0]>.95]; print(i,'휘도 5/50/95%%: %.0f %.0f %.0f'%tuple(np.percentile(v[:,:3]@np.float32([.0722,.7152,.2126])*255,(5,50,95))),flush=True)
    if os.environ.get('MODE')=='film':
        o=rd(olddir(i)+f'/rgba/{i:04d}.png'); o[...,:3]*=o[...,3:]; f=next(q for q in(G+f'AE/third/{d}/{i:04d}.png' for d in('v4f_3p','v4r_3p','v4_3p')) if os.path.exists(q)); f=rd(f); Pl=cv.resize(P,(1920,1080),interpolation=cv.INTER_AREA); n=(f+Pl[...,:3]-o[...,:3]).clip(0,1); n,f=[cv.resize(z,(W,H),interpolation=cv.INTER_CUBIC) for z in(n,f)]
        ys,xs=np.where(a[...,0]>.4); cy,cx=(ys.min()+ys.max())//2,(xs.min()+xs.max())//2; r=max(ys.max()-ys.min(),xs.max()-xs.min())//2+90; y0,x0=max(0,min(H-2*r,cy-r)),max(0,min(W-2*r,cx-r)); q=lambda z:cv.resize(z[y0:y0+2*r,x0:x0+2*r],(900,900),interpolation=cv.INTER_AREA if r>450 else cv.INTER_CUBIC); d=os.path.join(os.path.dirname(os.path.abspath(__file__)),'proof'); cv.imwrite(f'{d}/film_{os.path.basename(out)}_{i:04d}.jpg',(np.hstack([q(f),q(n)])*255).clip(0,255).astype('u1'),[1,93])
    return i
with ThreadPoolExecutor(4) as e: print('out5',list(e.map(one,F)))

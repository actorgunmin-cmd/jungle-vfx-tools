"""꽃등 빛 층: T_seq_b 의 bg 에서 꽃등만 골라 심 + 둘레 번짐을 더하기 층으로 떼어 낸다 (CPU). 사용: lamp.py a:b[:s] out=폴더 [prev=폴더 g=배율]"""
import sys,os;os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np,cv2
from pathlib import Path
cv2.setNumThreads(1);D=Path(os.environ.get('LD','deliver/T_seq_b'));H,W=1080,1920
FW=70.216*4128/77.4;CX,CY=W/2+672.,H/2+108.
HWM=np.loadtxt('deliver/wide/T_wide_homography.csv',delimiter=',',skiprows=1)[:,1:].reshape(-1,3,3)
xx,yy=np.meshgrid(np.arange(W,dtype='f4')+.5,np.arange(H,dtype='f4')+.5)
st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
TN=np.array((1.,.47,.13),'f4')   # 번짐 색: 호박
def g(x,s):
    k=max(1,int(s/6));p=int(s*3)//k+1;y=cv2.resize(x,(W//k,H//k),interpolation=cv2.INTER_AREA);return cv2.resize(cv2.GaussianBlur(y,(0,0),s/k,borderType=cv2.BORDER_REPLICATE),(W,H),interpolation=cv2.INTER_LINEAR)
PS=4;PW,PH=4128//PS,1512//PS;SC=np.diag([1/PS,1/PS,1.])
def raw(f):
    """한 장의 꽃등 밝기(색·밝기·높이로 고름)"""
    b=np.load(D/'bg'/('%04d.npz'%f))['rgb'].astype('f4');h=HWM[f];v=(h[1,0]*xx+h[1,1]*yy+h[1,2])/(h[2,0]*xx+h[2,1]*yy+h[2,2])
    m=np.maximum(b.max(-1),1e-5);S=st((b[...,0]-b[...,2])/m,.40,.68)*st(b[...,0],.45,1.3)*st(b[...,1]/m,.12,.3)*(1-st(v,CY-150,CY-40));return np.minimum(m,3.)*S
def speed(f):
    p=np.array([W/2,H/2,1.]);q=[HWM[k]@p for k in(max(f-1,0),min(f+1,359))];q=[a[:2]/a[2] for a in q];return float(np.hypot(*(q[1]-q[0])))/2
def plate():
    """모든 프레임을 넓은 판 좌표에 모아 꽃등 지도 하나를 만든다. 번짐이 시간에 따라 깜빡이지 않는다"""
    c=Path('work/lamp_plate_%s.npz'%D.name)
    if c.exists():q=np.load(c);return q['halo'],q['mask']
    from concurrent.futures import ThreadPoolExecutor as X
    F=[f for f in range(0,360,3) if (D/'bg'/('%04d.npz'%f)).exists()]
    def one(f):
        M=SC@HWM[f]@np.diag([4.,4.,1.]);l=cv2.resize(raw(f),(W//4,H//4),interpolation=cv2.INTER_AREA);w=np.full((H//4,W//4),max(np.exp(-(speed(f)/5)**2),1e-4),'f4');return [cv2.warpPerspective(z,M,(PW,PH),flags=cv2.INTER_LINEAR) for z in(l*w,w)]
    A=np.zeros((PH,PW),'f4');B=A.copy()
    for l,w in X(6).map(one,F):A+=l;B+=w
    m=A/np.maximum(B,1e-6);gp=lambda s:cv2.GaussianBlur(np.pad(m,64,mode='edge') if 0 else np.pad(m,64),(0,0),s/PS)[64:-64,64:-64]
    halo=gp(26)*.75+gp(85)*1.05;mask=st(gp(12),.015,.10);np.savez(c,halo=halo.astype('f4'),mask=mask.astype('f4'),m=m);print('판 지도',m.max(),halo.max());return halo,mask
def lamp(f,_c={}):
    if not _c:_c['p']=plate()
    b=np.load(D/'bg'/('%04d.npz'%f))['rgb'].astype('f4');M=np.linalg.inv(SC@HWM[f]);hl,mk=[cv2.warpPerspective(z,M,(W,H),flags=cv2.INTER_LINEAR) for z in _c['p']]
    # 심: 꽃등 자리 안의 따뜻한 빛(문턱 없이 비례라 빠른 회전에서 번져도 총량이 같다)
    l=np.clip(b[...,0]-1.25*b[...,2]-.12,0,2.5)*mk;return b,((l*.45+g(l,7)*.35)[...,None]*np.array((1.,.50,.15),'f4')+hl[...,None]*TN).astype('f4')
def agx(x,ex=1.6):   # air.agx 와 같은 식, CPU
    import torch,torch.nn.functional as TF
    x=np.maximum(x,0);x=x*(x+.0016)/(x+.0034)+np.array([.00045,.0012,.0019],'f4');l=torch.as_tensor((np.clip((np.log2(np.maximum(x*ex,2.**-13))+13)/19,0,1)*2-1).astype('f4'));return TF.grid_sample(LUT,l[None,None],align_corners=True,mode='bilinear')[0,:,0].permute(1,2,0).numpy()
if __name__=='__main__':
    o=dict(a.split('=') for a in sys.argv[2:]);out=Path(o['out']);out.mkdir(parents=True,exist_ok=True);r=[int(q) for q in sys.argv[1].split(':')];pv=o.get('prev');G=[float(q) for q in o.get('g','1').split(',')]
    if pv:
        import torch,torch.nn.functional as TF;torch.set_num_threads(2);LUT=torch.as_tensor(np.load('../early/agx.npy').astype('f4')).permute(3,0,1,2)[None];Path(pv).mkdir(parents=True,exist_ok=True)
    for f in range(r[0],r[1],r[2] if len(r)>2 else 1):
        if not (D/'bg'/('%04d.npz'%f)).exists():continue
        b,L=lamp(f);np.savez(out/('%04d.npz'%f),rgb=L.astype('f2'))
        if pv:
            q=np.load(D/'leaves'/('%04d.npz'%f))['rgba'].astype('f4');s=b+sum(np.load(D/l/('%04d.npz'%f))['rgb'].astype('f4') for l in('emit','air'));im=[]
            for k in G:im.append((agx((s+L*k)*(1-q[...,3:])+q[...,:3]).clip(0,1)*255).astype('u1')[...,::-1])
            cv2.imwrite(str(Path(pv)/('%04d.png'%f)),np.hstack(im) if len(im)>1 else im[0])

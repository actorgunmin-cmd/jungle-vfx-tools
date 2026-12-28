"""흐림 없는 1인칭 원판(plates_P2, 옛 카메라)을 고친 카메라 시점으로 옮긴다. recam.py <A|B> <원판 폴더> <출력 폴더>
위치는 같고 회전만 다르므로 화면 안쪽은 정확한 회전 투영이다. 비는 가장자리만 앞뒤 프레임에서 깊이로 다시 투영해 채운다. 새로 렌더한 프레임(출력 폴더에 이미 있음)은 건드리지 않는다"""
import sys,os,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor as X
S,SR,OU=sys.argv[1:4];os.makedirs(OU,exist_ok=True);cv2.setNumThreads(2);W,H,f=1920,1080,1920*28/36.;FR=list(range(72,100) if S=='A' else range(260,288))
N={int(r[0]):r[1:].reshape(4,4) for r in np.loadtxt('E:/GreenScreen_3D/AE/early/head_smooth.csv',delimiter=',')}
xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);DN=np.stack([(xx-W/2)/f,-(yy-H/2)/f,-np.ones_like(xx)],-1);cam={i:np.load(f'{SR}/{S}_bg_{i:04d}.npz')['cam'] for i in FR}
def ld(l,i):q=np.load(f'{SR}/{S}_{l}_{i:04d}.npz');return np.nan_to_num(q['rgba'].astype('f4')),np.nan_to_num(q['z'].astype('f4'),nan=900.,posinf=900.).clip(0,900)
def uv(j,P):
    c=(P-cam[j][:3,3])@cam[j][:3,:3];q=np.maximum(-c[...,2],1e-3);return (W/2+f*c[...,0]/q).astype('f4'),(H/2-f*c[...,1]/q).astype('f4'),q.astype('f4')
def pick(a,u,v):
    n=len(u);m=-(-n//2048)*2048;p=lambda q:np.pad(q,(0,m-n),mode='edge').reshape(-1,2048).astype('f4');return cv2.remap(a,p(u)-.5,p(v)-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(m,-1)[:n]
def go(i):
    if all(os.path.exists(f'{OU}/{S}_{l}_{i:04d}.npz') for l in('bg','emit')):return i,'있음'
    R=N[i][:3,:3];o=N[i][:3,3];D=DN@R.T;u,v,q=uv(i,cam[i][:3,3]+D);ed=np.minimum(np.minimum(u,W-u),np.minimum(v,H-v));w0=np.clip(ed/10.,0,1).astype('f4');A={l:ld(l,i) for l in('bg','emit')};z0=A['bg'][1];zb=cv2.remap(z0,u-.5,v-.5,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)/q
    out={l:cv2.remap(a[0],u-.5,v-.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*w0[...,None] for l,a in A.items()};zo={l:cv2.remap(a[1],u-.5,v-.5,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)/q for l,a in A.items()};have=w0.copy();ys,xs=np.where(w0<1);left=0
    if len(ys):
        P=o+D[ys,xs]*np.minimum(zb[ys,xs],200)[:,None]
        for j in sorted((k for k in FR if k!=i),key=lambda k:abs(k-i)):
            h=have[ys,xs]
            if h.min()>.999:break
            uj,vj,qj=uv(j,P);e=np.minimum(np.minimum(uj,W-uj),np.minimum(vj,H-vj));w=np.clip(e/10.,0,1)*(1-h);k=w>1e-3
            if not k.any():continue
            for l in out:
                a,z=ld(l,j);out[l][ys[k],xs[k]]+=pick(a,uj[k],vj[k])*w[k][:,None]
            have[ys[k],xs[k]]+=w[k]
        r=1-have;left=int((r>.01).sum())
        for l,a in A.items():out[l]+=cv2.remap(a[0],u-.5,v-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*r[...,None]
    for l in out:
        p=f'{OU}/{S}_{l}_{i:04d}';np.savez(p+'.part.npz',rgba=out[l].clip(0,None).astype('f2'),z=zo[l].astype('f4'),cam=N[i]);os.replace(p+'.part.npz',p+'.npz')
    return i,'가장자리 %d 화소, 이웃으로도 못 채운 것 %d'%(len(ys),left)
for r in X(4).map(go,FR):print(S,*r,flush=True)

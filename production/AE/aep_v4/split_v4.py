"""v4 레이어 분리 모듈. 합성기가 단계마다 put() 을 부르면, 그 단계의 변화를 AE 보통(Normal) 층 한 장으로 푼다.

D[k] = D[k-1]*(1-a) + P  가 정확히 성립하는 a, P 를 구한다 (D = 최종 룩까지 거친 표시색 0..1).
- 물체 층은 자기 알파를 a 로 넘긴다. 빛/그림자 층은 a 를 생략하면 필요한 최소 알파를 쓴다.
- 앞 단계는 16비트로 저장된 값을 다시 합친 결과를 쓰므로 오차가 쌓이지 않는다.
- 불투명도 t 는 정확히 '그 단계 전/후의 t 비율 섞기'가 된다.
저장: <root>/<layer>/<cut>/<frame:04d>.png  16bit RGBA, 검정 premultiplied. grain_add / grain_sub 는 RGB.
"""
import json,os,hashlib,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv,numpy as np,torch

# 아래에서 위 순서. 이 순서대로 put() 한다. 없는 층은 건너뛰면 finish() 가 빈 장을 쓴다.
LAYERS='''bg bg_shadow bg_air bg_lamp ship haze_far fly_far seed_far haze_mid light_bg shadow_bg leaves_back
actor actor_muzzle actor_shadow actor_bounce beam_near rope ride axolotl wish crown muzzle hearts
haze_near seed_near fly_near dust_near leaves_near canopy_L canopy_R fly_lens axolotl_lens finish'''.split()
OBJECT=set('ship leaves_back actor rope ride axolotl hearts leaves_near canopy_L canopy_R fly_lens axolotl_lens'.split())   # a 필수
CUTS=[(0,71),(100,259),(288,359)]            # 3인칭
POV=[(72,99),(260,287)]                     # 1인칭도 같은 모듈을 쓸 수 있다 (root 만 다르게)
Q=65535.
def cut(i):
    for a,b in CUTS+POV:
        if a<=i<=b:return a
    raise ValueError(f'컷 밖 프레임: {i}')
def enc(a):
    ok,b=cv.imencode('.png',cv.cvtColor(a,cv.COLOR_RGBA2BGRA if a.shape[2]==4 else cv.COLOR_RGB2BGR),[cv.IMWRITE_PNG_COMPRESSION,1]);assert ok;return b.tobytes()
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(f'{p.stem}.{os.getpid()}.tmp');t.write_bytes(data);os.replace(t,p)
_pool=ThreadPoolExecutor(4);_blank={}
def blank(h,w):
    if (h,w) not in _blank:_blank[h,w]=enc(np.zeros((h,w,4),'u2'))
    return _blank[h,w]

class Split:
    def __init__(s,i,root,disp,layers=None,objects=None):
        """disp(z,**kw) -> (3,H,W) 표시색 0..1, 그레인 전. 모든 단계에 같은 최종 룩을 적용한다.
        layers/objects: 1인칭처럼 층 이름이 다를 때만 준다 (아래에서 위, 첫 이름은 bg). AEP 빌더는 _order.json 을 읽는다."""
        s.layers=list(layers or LAYERS);s.objects=set(OBJECT if objects is None else objects)
        s.i,s.root,s.disp,s.prev,s.at,s.jobs,s.info=i,Path(root),disp,None,-1,[],{};s.cut=cut(i)
    def path(s,n):return s.root/n/str(s.cut)/f'{s.i:04d}.png'
    @torch.no_grad()
    def put(s,name,z,a=None,**kw):
        k=s.layers.index(name);assert k>s.at,f'{name} 순서가 틀림 (앞 층 {s.layers[s.at]})';s.at=k
        assert name not in s.objects or a is not None,f'{name} 은 알파가 필요함'
        D=s.disp(z,**kw).float().clamp(0,1);assert D.ndim==3 and D.shape[0]==3 and bool(torch.isfinite(D).all()),name
        if s.prev is None:
            assert name=='bg','첫 층은 bg';A=torch.ones_like(D[:1])
        else:
            B=s.prev;d=D-B
            need=torch.maximum(-d/B.clamp(min=1e-6),d/(1-B).clamp(min=1e-6)).amax(0,keepdim=True)
            need=torch.where(d.abs().amax(0,keepdim=True)<1/Q,torch.zeros_like(need),need)
            A=need.clamp(0,1)
            if a is not None:A=torch.maximum(A,a.float().reshape(1,*D.shape[1:]).clamp(0,1))
            A=(torch.ceil(A.double()*Q-1e-3)/Q).clamp(0,1).float()
        P=D if s.prev is None else D-s.prev*(1-A)
        P=torch.minimum((P.clamp(min=0)*Q).round()/Q,A)
        s.prev=P if s.prev is None else s.prev*(1-A)+P
        u=(torch.cat([P,A]).double()*Q).round().to(torch.int32).permute(1,2,0).cpu().numpy().astype('u2')
        s.info[name]=[float((s.prev-D).abs().max()*255),float(A.mean())]
        s.jobs.append(_pool.submit(lambda:save(s.path(name),blank(*u.shape[:2]) if not u[...,3].any() else enc(u))))
    def finish(s,final_png):
        """최종 PNG 를 저장한 뒤 부른다. 그레인과 8비트 반올림을 두 층으로 저장하고 빈 층을 채운다."""
        f=Path(final_png);raw=f.read_bytes();o=cv.imdecode(np.frombuffer(raw,'u1'),-1)[...,2::-1].astype('f8')/255
        g=o-s.prev.permute(1,2,0).double().cpu().numpy();h,w=g.shape[:2]
        for n,v in(('grain_add',g),('grain_sub',-g)):
            u=np.rint(np.clip(v,0,1)*Q).astype('u2');s.jobs.append(_pool.submit(lambda n=n,u=u:save(s.path(n),enc(u))))
        for n in s.layers:
            if n not in s.info:s.jobs.append(_pool.submit(save,s.path(n),blank(h,w)))
        for j in s.jobs:j.result()
        save(s.root/'_order.json',json.dumps(s.layers).encode())
        m=dict(frame=s.i,final=f.as_posix(),sha1=hashlib.sha1(raw).hexdigest(),grain_p99=float(np.percentile(np.abs(g[::4,::4]),99)*255),grain_max=float(np.abs(g).max()*255),layers=s.info)
        save(s.root/'_meta'/f'{s.i:04d}.json',json.dumps(m).encode());return m

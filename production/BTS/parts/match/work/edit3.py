"""02_Matchmove v2 : six steps, one full view at a time"""
import sys,os,edit2
from edit2 import *
_p={}
def PS_(k):
    if k not in _p:
        d,s=runs(k);L=[];c=[]
        for f,t,*_ in d:
            if t<s[0]:continue
            if c and f==c[-1][0]+1:c.append((f,t))
            else:
                if len(c)>15:L.append(c)
                c=[(f,t)]
        if len(c)>15:L.append(c)
        _p[k]=L
    return _p[k]
GRP={('T7',0):[0],('T7',-1):[2,1],('K7',-1):[2,1],('S2',-1):[-1]}
def TP(k,i,n,info=False):
    """a capture taken after frame n was drawn and before frame n+1 reached the window; any pass with the same view may supply it"""
    s=runs(k)[1]
    for g in GRP[k,i]:
        c=PS_(k)[g];q=[x[0] for x in c]
        if n not in q:continue
        j=q.index(n);t=c[j][1];t2=c[j+1][1] if j+1<len(c) else t+.25
        for d in(0,.006,.012):
            m=bisect.bisect_left(s,t2+d)-1
            if s[m]>=t+.009:return (m/60,d,g) if info else m/60
    if info:return None
    raise SystemExit(f'no capture {k} {n}')
def R(k,i,n):return mv('T5').at(T('T5',152,9.4,12.6)) if (k,i,n)==('T7',0,152) else mv(k).at(TP(k,i,n))   # f152 was not captured in the long pass; same window and view, earlier take
def a1(j):return view(R('T7',0,123+j),lerpR(PT,CV,io((j-8)/34)))
def a2(j):return view(mv('K5').at(G0+j/24),lerpR((0,84,1575),(0,84,1530),io(j/49)))
def a3(j):return view(R('K7',-1,98+j),lerpR(CV,(80,105,1415),io((j-14)/20)))
def a4(j):return view(R('S2',-1,139+j),lerpR(CV,PS,io(j/61)))
def a5(j):return view(R('T7',-1,140+max(j-2,0)//2),(24,118,1504))
def a6(j):return s6(j)
SEG=[('track',78,a1,'추적 결과 검증 · 벽의 점을 프레임마다 따라간 기록'),
('curve',50,a2,'점의 이동으로 카메라 회전(주황·파랑)과 배율(초록)만 근사 계산'),
('compare',72,a3,'추적점(주황)과 계산 위치(검정)의 차이 · 전체 중앙값 1.6픽셀'),
('set',62,a4,'같은 카메라를 3D 정글에 적용해 배우와 숲이 함께 움직임'),
('lock',48,a5,'총구 추적점을 화면에 고정해 궤적을 확인 (½ 속도)'),
('film',48,a6,'같은 총구 궤적에 섬광을 붙인 본편 장면 (½ 속도)')]
if __name__=='__main__':
    os.makedirs('fr3',exist_ok=True);k=int(sys.argv[1]);only=sys.argv[2:];i0=0
    for i,(name,n,f,t) in enumerate(SEG):
        for j in range(n):
            if i%3==k and (not only or name in only):cv2.imwrite(f'fr3/{i0+j:04d}.png',text(f(j),t,min(1,(j+1)/3)),[cv2.IMWRITE_PNG_COMPRESSION,1])
        i0+=n
    print('N',i0,round(i0/24,2))

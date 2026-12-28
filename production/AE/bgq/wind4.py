"""v4 바람: 돌풍이 장면을 왼쪽 앞에서 오른쪽 뒤로 지나간다. 되풀이 없음(360프레임 전체가 다른 값), 시간에 매끈(가우스 봉우리 + 느린 sin). numpy 만 쓴다.
t 는 영화 프레임(24fps). 물체마다 도착 시각(delay)·주기·위상이 다르다. 잔잔할 때도 폭의 1/3 로 계속 흔들린다"""
import math,numpy as np
TAU=2*math.pi
GUST=((-24,.75),(33,1.),(90,.60),(130,.95),(189,.72),(233,1.),(292,.80),(341,1.),(400,.6))   # (가운데 프레임, 세기) 간격 40~59프레임, 불규칙
def gust(t):
    t=np.asarray(t,float);y=0.
    for c,a in GUST:d=t-c;y=y+a*np.exp(-.5*(d/np.where(d<0,10.,17.))**2)
    return y/(1+.06*y)
def delay(x,y,z=0.):return np.clip(6.5*(.92*np.asarray(x)+.36*(np.asarray(y)-5.))-1.6*np.asarray(z),-34,46)   # m → 프레임: 바람 속도 약 3.7 m/s, 위쪽 수관이 조금 먼저 받는다
def modes(t,P1,P2,ph,dl):
    """(Q1,H1,Q2,H2,L): 첫째 휘기와 그 직교 성분, 둘째(빠른 작은) 휘기, 바람 쪽 기울기. ph: 난수 4개(0~1)"""
    u=np.asarray(t,float)-dl;g=gust(u);e1=.34+.66*g;e2=.16+.84*gust(u-7.)
    a=TAU*(u/P1+ph[0])+.55*np.sin(TAU*(u/211.+ph[1]));b=TAU*(u/P2+ph[2])+.6*np.sin(TAU*(u/163.+ph[3]))
    return e1*np.sin(a),e1*np.cos(a),e2*np.sin(b),e2*np.cos(b),gust(u-4.)-.46
def rnd(name,n=8):
    """물체 이름으로 정해지는 난수: 배경 층과 발광 층에서 같은 물체가 같은 바람을 받는다"""
    h=2166136261
    for c in name.encode():h=((h^c)*16777619)&0xffffffff
    return np.random.default_rng(h).random(n)
if __name__=='__main__':
    t=np.arange(0,360);g=gust(t);print('돌풍',g.min().round(2),g.mean().round(2),g.max().round(2));q=modes(t,62.,27.,(.1,.4,.7,.2),0.)
    for n,x in zip('Q1 H1 Q2 H2 L'.split(),q):F=abs(np.fft.rfft((x-x.mean())*np.hanning(360)))**2;f=np.fft.rfftfreq(360,1/24);print(n,'평균 %.2f 최대 %.2f 2Hz 위 비율 %.4f'%(x.mean(),abs(x).max(),F[f>2].sum()/F.sum()))

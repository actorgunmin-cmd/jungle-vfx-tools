"""BTS_03 matchmove part: one full view at a time, same action (source f144-199) through every stage"""
import sys,os,bisect,json,cv2,av,csv,numpy as np
sys.path.insert(0,'E:/GreenScreen_3D/BTS/cut15/work')
sys.dont_write_bytecode=True
from cut import io,out,lerpR,view,label,W,H
from lib import V
B='E:/GreenScreen_3D/';M=B+'BTS/parts/match/rec/'
TAKE=os.environ.get('TAKE','T5')
_c={}
def mv(k):
    if k not in _c:_c[k]=V({'src':B+'Rope_Action_1080p_15s.mp4','film':B+'Review/Jungle_15s_v5_2.5K.mp4'}.get(k,M+k+'.mp4'))
    return _c[k]
_l={}
def runs(k):
    """every played pass = list of (scene frame, draw time) in strictly rising frame order"""
    if k not in _l:
        d=json.load(open(M+'log/'+k+'.drawn.json'));s=[x[1] for x in json.load(open(M+'log/'+k+'.shots.json'))];_l[k]=(d,s)
    return _l[k]
def T(k,n,lo,hi):
    """movie time showing scene frame n inside [lo,hi] s: the last capture before the next frame was drawn"""
    d,s=runs(k);r=None
    for j,(f,t,*_) in enumerate(d):
        if f!=n or t<s[0]:continue
        t2=d[j+1][1] if j+1<len(d) and d[j+1][0]!=n else t+.045
        t2=min(t2,t+.3)
        i=bisect.bisect_left(s,t2)-1
        if lo<=i/60<=hi:return i/60
    raise SystemExit(f'{k}: frame {n} not in {lo}-{hi}')
FULL=(0,28,1869);PT=(21,101,1536);PS=(53,105,1472)
mu={int(r['i']):(float(r['x']),float(r['y'])) for r in csv.DictReader(open(B+'MuzzleLock/track.csv',encoding='utf-8-sig')) if float(r['visible'])>0}
def follow(n,w=860.):
    k=np.arange(n-9,n+10);k=[i for i in k if i in mu and 136<=i<=167];g=np.exp(-.5*((np.array(k)-n)/3.)**2);g/=g.sum()
    x=sum(a*mu[i][0] for a,i in zip(g,k));h=w*9/16
    return min(max(x-.36*w,0),1920-w),1080-h,w
def A(j):return mv('src').at((124+j)/24)                                     # source, runs straight into frame 145
def B_(j):return view(mv(TAKE).at(T(TAKE,145+j,9.4,12.6)),lerpR(PT,FULL,io((j-4)/18)))
def C(j):return view(mv(TAKE).at(T(TAKE,145+j,15.95,17.6)),lerpR((0,60,1575),(180,190,1180),out(j/16)))
def Rr(j):return view(mv('S1').at(T('S1',145+j,1.3,4.)),lerpR(PS,(0,60,1575),io((j+1)/16)))
def D(j):return view(mv('S1').at(T('S1',173+j,9.8,12.95)),(0,60,1575))
def E_(j):return view(mv('S1').at(T('S1',145+j,18.95,21.7)),lerpR((60,110,1400),(300,280,960),io((j+2)/28)))
def F(j):return view(mv('S1').at(T('S1',148+j,32.3,39.8)+(j==7)/60),lerpR(FULL,PS,io((j-6)/24)))
def G(j):
    f=mv('film').at((142+j)/24);x,y,w=follow(142+j);k=f.shape[1]/1920;return view(f,(x*k,y*k,w*k))
import cut
src=__import__('inspect').getsource(cut.label).replace('y0,x0=H-112,56','y0,x0=H-186,56').replace('H-230))/230','H-300))/300')
assert 'H-186' in src and 'H-300' in src;exec(src,cut.__dict__);label=cut.label   # caption sits on the picture, clear of the timeline buttons
SEG=[('plate',20,A,None),('track',56,B_,'TRACKING'),('lock',24,C,'TRACKING'),('repro',28,Rr,'MATCHMOVE'),('set',28,D,'MATCHMOVE'),('sweep',28,E_,'MATCHMOVE'),('look',52,F,'MATCHMOVE'),('film',22,G,None)]
def cap(i,j,n,t):
    if not t:return 0
    a=1.
    if i==0 or SEG[i-1][3]!=t:a=io((j+1)/4)
    if i==len(SEG)-1 or SEG[i+1][3]!=t:a*=1-io((j-n+4)/4)
    return a
if __name__=='__main__':
    os.makedirs('fr',exist_ok=True);k=int(sys.argv[1]);only=sys.argv[2:] ;i0=0
    for i,(name,n,f,t) in enumerate(SEG):
        for j in range(n):
            if i%3==k and (not only or name in only):cv2.imwrite(f'fr/{i0+j:04d}.png',label(f(j),t,cap(i,j,n,t)),[1,1][:0]+[cv2.IMWRITE_PNG_COMPRESSION,1])
        i0+=n
    print('N',i0,i0/24)

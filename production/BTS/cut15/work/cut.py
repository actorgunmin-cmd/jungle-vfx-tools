import sys,os
from lib import *
from PIL import Image,ImageDraw,ImageFont
W,H=1920,1080
cv2.setNumThreads(4)
def io(u):u=min(max(u,0),1);return u*u*u*(u*(u*6-15)+10)
def out(u):u=min(max(u,0),1);return 1-(1-u)**3
def pw(k,x):
    a=[p[0] for p in k];b=[p[1] for p in k];return float(np.interp(x,a,b))
def lerpR(a,b,u):   # log-scale zoom around a fixed point: no swimming
    w=np.exp(np.log(a[2])*(1-u)+np.log(b[2])*u)
    v=u if abs(a[2]-b[2])<1e-6 else (w-a[2])/(b[2]-a[2])
    return (a[0]+(b[0]-a[0])*v,a[1]+(b[1]-a[1])*v,w)
def view(img,r):
    x,y,w=r;s=W/w
    if s<0.98: img=cv2.GaussianBlur(img,(0,0),.35/s)
    M=np.float32([[s,0,-x*s+(s-1)/2],[0,s,-y*s+(s-1)/2]])
    o=cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_LANCZOS4 if s>1.02 else cv2.INTER_AREA if 0 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    if s>1.25:   # light unsharp so enlarged UI stays crisp
        b=cv2.GaussianBlur(o,(0,0),.55*s);o=cv2.addWeighted(o,1.28,b,-.28,0)
    return o
def paste(o,img,panel,r,a):
    """hi-res original laid exactly over its UI panel, faded by a"""
    if a<=0:return o
    s=W/r[2];k=panel[2]/img.shape[1]*s;tx=(panel[0]-r[0])*s;ty=(panel[1]-r[1])*s
    if k<.98:img=cv2.GaussianBlur(img,(0,0),.42/k)
    M=np.float32([[k,0,tx],[0,k,ty]])
    p=cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    m=cv2.warpAffine(np.ones(img.shape[:2],np.float32),M,(W,H),flags=cv2.INTER_LINEAR)[...,None]*a
    return (o*(1-m)+p*m+.5).astype(np.uint8)
def smear(k,f,x):   # recording at sped-up time with real half-shutter average
    a,b=f(x),f(x+.5);n=int(abs(b-a)*rec(k).fps)+1;n=min(n,7)
    if n<2:return rec(k).at(a)
    return (sum(rec(k).at(a+(b-a)*i/(n-1)).astype(np.float32) for i in range(n))/n+.5).astype(np.uint8)
FULL=(0,28,1869);PL=(5,98,782);NR=(794,600,782)
_n={}
def distinct(k,t0,t1,thr=.25):
    if (k,t0) in _n:return _n[k,t0]
    v=rec(k);L=[];last=None
    for i in range(int(t0*v.fps),int(t1*v.fps)):
        a=v.at(i/v.fps);g=cv2.resize(a[60:1000,60:1500],(720,470),interpolation=3).astype(np.float32)
        if last is None or np.abs(g-last).mean()>thr:L.append(i/v.fps);last=g
    _n[k,t0]=L;return L
def A(j):
    n=100+j;f=film(n);s=rec('src').at(n/24);u=io((j-10)/10)
    x=int(round(u*W))
    if x<=0:return f
    if x>=W:return s
    o=f.copy();o[:,:x]=s[:,:x];o[:,max(0,x-2):x+2]=235;return o
def Bb(j):
    n=126+j;r=rec('04').at(tsf('04',n+1))
    if j<34:
        u=io((j+1)/17);v=lerpR(PL,FULL,u);o=view(r,v);return paste(o,rec('src').at(n/24),PL,v,1-io((j-9)/7))
    u=io((j-34)/15);v=lerpR(FULL,NR,u);o=view(r,v)
    m=cv2.imread(B+f'BTS/actual/maps/normal/{n:04d}.png');return paste(o,m,NR,v,io((j-42)/6))
def C(j):return view(rec('2b').at(tsf('2b',181+j)),lerpR((0,60,1575),(170,150,1290),out(j/40)*.9+j/360))
KD=[(0,7.3),(5,8.4),(8,9.65),(27,12.1),(29,13.35),(40,15.7),(41,17.1),(47,18.0),(48,20.1),(52,20.9),(53,23.3),(56,24.2)]
def D(j):
    o=smear('03',lambda x:pw(KD,x),j).copy();o[:,1578:]=rec('03').at(pw(KD,j))[:,1578:]   # panel text never ghosts
    return view(o,lerpR((786,215,1134),(820,245,1090),.45*out(j/56)+.55*j/56))
def D2(j):return view(rec('03').at(tsf('03',169+j,60)),lerpR((0,60,1575),(60,90,1460),out(j/14)))
KE=[(0,26.75),(25,31.0)]
def E_(j):return view(rec('u2').at(pw(KE,j)),lerpR((0,60,1720),(120,100,1300),io((j+2)/30)))
def KF(x):return 29.9+x*3.1/12 if x<12 else 44.55+(x-12)*.05 if x<16 else pw([(16,45.05),(22,45.7),(34,46.62)],x)
def F(j):
    a=lambda x:min(KF(x),33.0) if j<12 else KF(x)
    return view(rec('05').at(a(j)),lerpR((90,144,1430),(150,150,1330),out(j/12)) if j<12 else lerpR((90,144,1430),(130,156,1390),out((j-12)/22)))
def KG(x):return pw([(0,13.95),(7,15.3),(10,15.75)],x) if x<11 else pw([(11,16.75),(14,17.7),(24,19.5),(24.01,20.42),(32,20.8)],x)
def G(j):return view(rec('07').at(KG(j)),lerpR((0,60,1700),(215,150,1320),out(j/24)))
def Hh(j):
    L=distinct('01',18.57,19.42);return view(rec('01').at(L[min(j,len(L)-1)]),lerpR((0,40,1840),(60,150,1330),io((j+2)/17)))
def I(j):return film(82+j)
def J(j):return film(174+j)
SEG=[('hook',26,A,None),('maps',54,Bb,'KEY   DEPTH   NORMAL'),('mesh',36,C,'DEPTH MESH'),('relight',56,D,'RELIGHT'),('relit',14,D2,'RELIGHT'),('forest',26,E_,'UNREAL ENGINE'),('ship',34,F,'PIRATE SHIP'),('pov',32,G,'FIRST PERSON'),('rig',16,Hh,'CREATURE RIG'),('film1p',18,I,None),('film3p',40,J,None)]
ft=ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf',30)
def label(o,t,a):
    if not t or a<=0:return o
    im=Image.new('L',(620,70),0);d=ImageDraw.Draw(im);x=12
    for c in t:d.text((x,18),c,font=ft,fill=255);x+=d.textlength(c,font=ft)+3.2
    m=np.asarray(im).astype(np.float32)/255;y0,x0=H-112,56
    g=np.clip((np.arange(H)-(H-230))/230,0,1)[:,None,None]**1.4*.62*a
    o=o.astype(np.float32)*(1-g);r=o[y0:y0+70,x0:x0+620];mm=(m*a*.95)[...,None];r[:]=r*(1-mm)+242*mm
    return (o+.5).astype(np.uint8)
def frames():
    i=0
    for name,n,f,t in SEG:
        for j in range(n):yield i,name,j,n,f,t;i+=1
def make(name,j,n,f,t):
    o=f(j)
    if name=='maps':a=io((j-14)/5)*(1-io((j-38)/5))
    elif name=='rig':a=io((j-4)/4)*(1-io((j-n+4)/4))
    elif name=='relight':a=io((j+1)/4)
    elif name=='relit':a=1-io((j-8)/5)
    else:a=io((j+1)/4)*(1-io((j-n+4)/4))
    return label(o,t,a)
if __name__=='__main__':
    dst=sys.argv[1];N=sum(s[1] for s in SEG);print(N,N/24)
    os.makedirs('fr',exist_ok=True)
    k,m=int(sys.argv[2]),int(sys.argv[3]);only=sys.argv[4].split(',') if len(sys.argv)>4 else None
    for i,name,j,n,f,t in frames():
        if only and name not in only:continue
        if SEG.index(next(s for s in SEG if s[0]==name))%m!=k:continue
        o=make(name,j,n,f,t);assert o.shape==(H,W,3)
        cv2.imwrite(f'fr/{i:04d}.png',o,[cv2.IMWRITE_PNG_COMPRESSION,1])

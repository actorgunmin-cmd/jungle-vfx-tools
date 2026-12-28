"""decode a finished 4K file and compare every frame with its source PNG and with the neighbours (order). check_out.py file first table ; native 2560x1440 sources (8/16 bit) are also compared at full size"""
import sys,av,cv2,numpy as np
from make_qhd2 import rows,find
def rd(p):
    s=cv2.imread(p,cv2.IMREAD_COLOR|cv2.IMREAD_ANYDEPTH);return s.astype('f4')/(257 if s.dtype==np.uint16 else 1)
c=av.open(sys.argv[1]);v=c.streams.video[0];X=v.codec_context;o=int(sys.argv[2]) if len(sys.argv)>2 else 0;v.thread_type='AUTO'
P={n:p for n,p,h in rows(sys.argv[3])};g=lambda n:rd(find(P[n])) if n in P else None
prev=None;N=[];cur=g(o);k=0;D=[];Bi=[];bad=[];pts=[]
lo,hi=[int(x) for x in sys.argv[4:6]] if len(sys.argv)>5 else (0,10**9)          # part of the film: every frame is decoded, only lo..hi are compared
for f in c.decode(v):
    if k<lo or k>hi:
        pts.append(float(f.pts*f.time_base));k+=1
        if k==lo:prev,cur=g(o+k-1),g(o+k)
        continue
    ten='10' in f.format.name;t='<u2' if ten else 'u1';d=4 if ten else 1
    y,u,w=[np.frombuffer(p,t).reshape(p.height,-1)[:,:p.width].astype('f4')/d for p in f.planes]
    A=lambda a:cv2.resize(a,(960,540),interpolation=cv2.INTER_AREA)
    Y=(A(y)-16)/219;U=(A(u)-128)/224;V=(A(w)-128)/224;R=Y+1.5748*V;B=Y+1.8556*U;G=(Y-.2126*R-.0722*B)/.7152;q=np.clip(np.dstack([B,G,R]),0,1)*255
    if cur.shape==(*y.shape,3) and y.shape[0]>1080:N.append((float(np.abs((y-16)/219*255-cur@np.array([.0722,.7152,.2126],'f4')).mean()),o+k))
    nx=g(o+k+1);e=[9e9 if s is None else float(np.abs(q-A(s)).mean()) for s in(prev,cur,nx)]
    D.append(e[1]);Bi.append((q-A(cur)).mean((0,1)))
    if e[1]>=min(e[0],e[2]):bad.append((o+k,[round(z,2) for z in e]))
    pts.append(float(f.pts*f.time_base));prev,cur=cur,nx;k+=1
print(sys.argv[1],v.name if hasattr(v,'name') else '',X.name,X.profile,f.format.name,f.width,f.height,'fps',v.average_rate,'frames',k,'len',round(float(v.duration*v.time_base),3),'cs/prim/trc/range',f.colorspace,X.color_primaries,X.color_trc,f.color_range)
print('diff mean',round(np.mean(D),3),'worst',round(max(D),3),'at',o+lo+int(np.argmax(D)),'bias BGR',np.mean(Bi,0).round(3),'worst bias',round(float(np.abs(Bi).max()),3),'pts even',bool(np.allclose(np.diff(pts),1/24,atol=1e-3)),'not closest to own source:',bad)

print('frames at the size of the film',len(N),'full-size luma diff mean/worst',(round(np.mean([a for a,_ in N]),3),max(N)) if N else '-')

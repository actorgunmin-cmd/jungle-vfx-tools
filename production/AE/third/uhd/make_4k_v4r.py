"""v4 finished PNGs (1920x1080, order and sha1 from v4r_frames_sha1.txt) -> UHD 3840x2160 24 fps, CPU only.
make_4k_v4r.py out.mp4 out.mov [first last]   H.264 High 8 bit 4:2:0 + ProRes 422 HQ 10 bit 4:2:2, both BT.709 limited range"""
import sys,os,hashlib,av,cv2,numpy as np,time
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
os.chdir(os.path.dirname(os.path.abspath(__file__)));from scale import up
cv2.setNumThreads(2);R='E:/GreenScreen_3D/'
def rows():
    for l in open('../v4r_frames_sha1.txt',encoding='utf8'):
        w=l.split()
        if len(w)>=3 and w[0].isdigit():yield int(w[0]),w[1],w[2]
def find(p):
    for q in(p,R+p,R+'AE/third/'+p):
        if os.path.exists(q):return q
    raise SystemExit('missing '+p)
def half_h(c):  # chroma sits on the left luma sample
    p=np.pad(c,((0,0),(1,1)),'edge');return(p[:,:-2]+2*p[:,1:-1]+p[:,2:])[:,::2]/4
def work(r):
    n,p,h=r;b=open(find(p),'rb').read()
    assert h in(hashlib.sha1(b).hexdigest(),hashlib.sha1(b).hexdigest()[:len(h)]),f'{n} sha1 differs'
    s=cv2.imdecode(np.frombuffer(b,'u1'),cv2.IMREAD_COLOR);assert s.shape==(1080,1920,3),(n,s.shape)
    B,G,Rr=cv2.split(up(s)/255);Y=.2126*Rr+.7152*G+.0722*B;U=half_h((B-Y)/1.8556);V=half_h((Rr-Y)/1.5748)
    q=lambda x,a,o,hi,t:np.clip(np.rint(x*a+o),0,hi).astype(t)
    a=[q(Y,219,16,255,'u1')]+[q((c[::2]+c[1::2])/2,224,128,255,'u1') for c in(U,V)]
    b=[q(Y,876,64,1023,'<u2')]+[q(c,896,512,1023,'<u2') for c in(U,V)]
    return n,a,b
def frame(pl,fmt,i):
    f=av.VideoFrame(3840,2160,fmt);f.pts=i;f.time_base=Fraction(1,24);f.colorspace=f.color_range=f.color_primaries=f.color_trc=1
    for P,a in zip(f.planes,pl):
        w=a.shape[1]*a.itemsize;m=np.zeros((P.height,P.line_size),'u1');m[:,:w]=a.view('u1').reshape(a.shape[0],w);P.update(m.tobytes())
    return f
def stream(c,codec,fmt,opt,thr):
    s=c.add_stream(codec,rate=24);s.width,s.height,s.pix_fmt=3840,2160,fmt;s.options=opt;X=s.codec_context
    X.color_primaries=X.color_trc=X.colorspace=X.color_range=1;X.time_base=Fraction(1,24);X.thread_count=thr;return s
if __name__=='__main__':
    o4,om=sys.argv[1:3];L=list(rows())
    assert [r[0] for r in L]==list(range(360)),'order'
    if len(sys.argv)>3:L=L[int(sys.argv[3]):int(sys.argv[4])+1]
    assert not os.path.exists(o4) and not os.path.exists(om),'output exists'
    A=av.open(o4,'w',options={'movflags':'+faststart'});M=av.open(om,'w',format='mov')
    a=stream(A,'libx264','yuv420p',{'crf':'16','preset':'slow','profile':'high','level':'5.1','x264-params':'colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:vbv-maxrate=120000:vbv-bufsize=160000:keyint=48'},10)
    m=stream(M,'prores_ks','yuv422p10le',{'profile':'3','vendor':'apl0'},6);t=time.time()
    with ThreadPoolExecutor(4) as E:
        for k in range(0,len(L),8):
            for i,(n,x,y) in enumerate(E.map(work,L[k:k+8]),k):
                for c,s,f in((A,a,frame(x,'yuv420p',i)),(M,m,frame(y,'yuv422p10le',i))):
                    for z in s.encode(f):c.mux(z)
            print(L[min(k+7,len(L)-1)][0],round(time.time()-t),flush=True)
    for c,s in((A,a),(M,m)):
        for z in s.encode():c.mux(z)
        c.close()
    print('done',round(time.time()-t),flush=True)

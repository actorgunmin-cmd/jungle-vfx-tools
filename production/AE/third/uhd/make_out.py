"""finished 1080 PNGs (order, path and sha1 from ../v4f_table.csv) -> 2560x1440 24 fps H.264, straight from the PNG: one scale, one RGB->YUV. OUT=WxH CRF= MAXR= make_out.py out.mp4 [first last] [table]"""
import sys,os,csv,time;import make_4k_v4r as K;import scale,av,cv2,hashlib,numpy as np
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
W,H=[int(x) for x in os.environ.get("OUT","2560x1440").split("x")];scale.S=(W,H)
def rows(t='../v4f_table.csv'):
    for r in csv.reader(open(t)):
        if r and r[0].isdigit():yield int(r[0]),r[1],r[3]
def find(p):
    q=os.path.normpath(os.path.join('..',p))          # paths in the table are relative to AE/third
    if not os.path.exists(q):raise SystemExit('missing '+p)
    return q
def work(r):
    n,p,h=r;b=open(find(p),'rb').read();assert hashlib.sha1(b).hexdigest()==h,f'{n} sha1 differs from the table'
    s=cv2.imdecode(np.frombuffer(b,'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_ANYDEPTH);assert s.shape in((1080,1920,3),(1440,2560,3),(H,W,3)),(n,s.shape);m=65535. if s.dtype==np.uint16 else 255.
    # a 2560x1440 picture (8 or 16 bit) goes in as it is, a 1080 one is enlarged once
    B,G,R=cv2.split((s.astype('f4') if s.shape[0]==H else scale.up(s if m==255 else s.astype('f4')/257)*(m/255))/m);Y=.2126*R+.7152*G+.0722*B;U=K.half_h((B-Y)/1.8556);V=K.half_h((R-Y)/1.5748);q=lambda x,a,o:np.clip(np.rint(x*a+o),0,255).astype('u1')
    return n,[q(Y,219,16)]+[q((c[::2]+c[1::2])/2,224,128) for c in(U,V)]
def frame(pl,i):
    f=av.VideoFrame(W,H,'yuv420p');f.pts=i;f.time_base=Fraction(1,24);f.colorspace=f.color_range=f.color_primaries=f.color_trc=1
    for P,a in zip(f.planes,pl):m=np.zeros((P.height,P.line_size),'u1');m[:,:a.shape[1]]=a;P.update(m.tobytes())
    return f
if __name__=='__main__':
    o=sys.argv[1];L=list(rows(sys.argv[4] if len(sys.argv)>4 else '../v4f_table.csv'))
    if len(sys.argv)>3:L=L[int(sys.argv[2]):int(sys.argv[3])+1]
    else:assert [r[0] for r in L]==list(range(360)),'the table is not 0-359'
    assert not os.path.exists(o),'output exists';tmp=o[:-4]+'_part.mp4';A=av.open(tmp,'w',options={'movflags':'+faststart'});a=A.add_stream('libx264',rate=24);a.width,a.height,a.pix_fmt=W,H,'yuv420p'
    a.options={'crf':os.environ.get('CRF','14'),'preset':'slow','profile':'high','level':'5.1','x264-params':'colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:vbv-maxrate={0}:vbv-bufsize={0}'.format(os.environ.get('MAXR','80000'))+':keyint=48'};X=a.codec_context;X.color_primaries=X.color_trc=X.colorspace=X.color_range=1;X.time_base=Fraction(1,24);X.thread_count=12;t=time.time()
    with ThreadPoolExecutor(5) as E:
        for k in range(0,len(L),10):
            for i,(n,p) in enumerate(E.map(work,L[k:k+10]),k):
                for z in a.encode(frame(p,i)):A.mux(z)
    for z in a.encode():A.mux(z)
    A.close();os.replace(tmp,o);print('done',len(L),'frames',round(time.time()-t),'s',os.path.getsize(o)>>20,'MB',flush=True)

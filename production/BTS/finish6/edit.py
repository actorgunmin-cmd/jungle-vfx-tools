"""Two 15s production breakdowns. Cut the actual recorded windows and lossless production passes only.
Run from E:/GreenScreen_3D with E:/ComfyUI/.venv/Scripts/python.exe -B BTS/finish6/edit.py 1 <name>
"""
from pathlib import Path
from fractions import Fraction
import av,cv2 as cv,numpy as np,os,sys,csv,json,bisect,re,hashlib,time
ROOT=Path('E:/GreenScreen_3D')
os.chdir(ROOT)
W,H=1920,1080
cv.setNumThreads(1)
def rgb(f):return f.to_ndarray(format='bgr24',src_colorspace='ITU709',dst_colorspace='ITU709',interpolation='BICUBIC')
B=Path('BTS');D=B/'finish6';A=B/'parts/model/work/axo/rec'
sys.path.insert(0,str((B/'parts/match/work').absolute()))
import edit3 as mm
# Shot times are from the stored capture logs, not from Blender's real-time playback rate.
def seq(path,times):
    with av.open(str(path)) as v:
        s=v.streams.video[0];s.codec_context.thread_count=2;s.codec_context.thread_type='AUTO'
        lo=float(s.time_base)*(s.start_time or 0)
        t0=times[0]+lo
        if t0>0.4:v.seek(max(0,int((t0-.09)/float(s.time_base))),stream=s)
        it=v.decode(s);q=next(it);r=next(it)
        for tt in times:
            t=tt+lo
            while r is not None and r.time<=t+.000001:q,r=r,next(it,None)
            b=q if r is None or abs(q.time-t)<=abs(r.time-t) else r
            assert abs(b.time-t)<.28,(path,t,b.time)
            yield rgb(b),str(path),round(b.time-lo,5)
def sample(path,a,b,n):yield from seq(path,np.linspace(a,b,n))
def png(path,start,end):
    for i in range(start,end+1):
        p=path/f'{i:04d}.png';m=cv.imread(str(p),cv.IMREAD_UNCHANGED)
        assert m is not None,p
        im=cv.resize(m[:,:,:3],(W,H),interpolation=cv.INTER_AREA)
        if im.dtype==np.uint16:im=cv.convertScaleAbs(im,alpha=1/257)
        yield im,str(p),i
def track(k,p,a,b):
    for n in range(a,b+1):
        im=mm.R(k,p,n)
        fn,t=(k,mm.TP(k,p,n)) if (k,n)!=('T7',152) else ('T5',mm.T('T5',152,9.4,12.6))
        yield im,fn+' '+str(n),round(t,5)
def one():
    g=B/'parts/comfy/rec/comfy_take3.mp4'
    f=Path('AE/third/v5b/v6/qhd')
    # Roto: input and overall node routing, node evaluation, matte, corresponding foreground
    yield 'Comfy graph',sample(g,2.9,6.95,36)
    yield 'CorridorKey 2',sample(g,26.8,46.4,22)
    yield 'alpha',sample(g,71.36,75.35,21)
    yield 'key',sample(g,81.35,89.8,29)
    # One uninterrupted movement across the source, layout, and comp views
    yield 'tracking',track('T7',0,123,149)
    yield 'camera match',track('S2',-1,150,199)
    yield 'composite',png(f,200,218)
    dn=B/'recordings/Jungle_Blender_capture_09_Depth_Normal_2.mp4'
    kl=B/'recordings/Jungle_Blender_capture_10_Key_light_2.mp4'
    yield 'depth',sample(dn,4.06,6.18,18)
    yield 'normal',sample(dn,7.53,10.12,20)
    yield 'mesh',sample(dn,19.04,21.56,26)
    yield 'lighting',sample(kl,3.53,11.92,56)
    yield 'relit final',png(f,36,71)

def encode(shots,out):
    fp=D/(out+'.mp4');tmp=D/(out+'.partial.mp4');t0=time.time()
    assert not tmp.exists() and not fp.exists() and not (D/(out+'.csv')).exists()
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as c, (D/(out+'.csv')).open('x',newline='',encoding='utf8') as log:
        s=c.add_stream('libx264',rate=24);x=s.codec_context
        x.width=W;x.height=H;x.pix_fmt='yuv420p';x.time_base=Fraction(1,24)
        x.thread_count=5;x.color_primaries=x.color_trc=x.colorspace=x.color_range=1
        x.options={'crf':'12','preset':'slow','profile':'high','x264-params':'colorprim=bt709:transfer=bt709:colormatrix=bt709:fullrange=off:keyint=48:aq-mode=3'}
        wr=csv.writer(log);wr.writerow(['frame','step','capture_or_png','capture_sec_or_frame','mean8','frame_diff','digest'])
        j=0;prev=None
        for label,src in shots:
            start=j
            for im,path,at in src:
                assert im.shape==(H,W,3) and im.dtype==np.uint8,(im.shape,path)
                thumb=cv.resize(im,(320,180),interpolation=cv.INTER_AREA)
                diff=0 if prev is None else cv.absdiff(thumb,prev).mean();prev=thumb
                wr.writerow([j,label,path,at,'%.2f'%thumb.mean(),'%.2f'%diff,hashlib.sha1(thumb).hexdigest()[:12]])
                v=av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format='bgr24').reformat(format='yuv420p',dst_colorspace='ITU709',dst_color_range='MPEG')
                v.pts=j;v.time_base=Fraction(1,24);v.color_primaries=v.color_trc=v.colorspace=v.color_range=1
                if j==start:v.pict_type=av.video.frame.PictureType.I
                for p in s.encode(v):c.mux(p)
                j+=1
            log.flush();print(start,j-1,label,round(time.time()-t0,1),flush=True)
        assert j==360,j
        for p in s.encode():c.mux(p)
    with av.open(str(tmp)) as c:
        s=c.streams.video[0];s.codec_context.thread_count=3
        assert len(c.streams)==1 and s.frames==360 and s.average_rate==24 and s.duration*s.time_base==15
        for k,v in enumerate(c.decode(s)):
            assert v.pts*v.time_base==Fraction(k,24) and (v.width,v.height)==(1920,1080)
            assert v.color_range==1 and v.colorspace==1
            assert not v.is_corrupt and np.frombuffer(v.planes[0],np.uint8)[::43].std()>8,k
        assert k==359
    tmp.rename(fp);print('verified',fp,fp.stat().st_size,'bytes',round(time.time()-t0,1),'s',flush=True)
if __name__=='__main__':encode(one() if sys.argv[1]=='1' else two(),sys.argv[2])

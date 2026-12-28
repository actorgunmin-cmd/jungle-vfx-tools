from pathlib import Path
import os,sys,gc,time
import cv2 as cv, numpy as np
d=Path(__file__).resolve().parent
video=d.parent/'Rope_Action_1080p_15s.mp4'
cv.setNumThreads(4)
def disk(r): return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
def make_guide(f):
    b,g,r=cv.split(f)
    diff=cv.subtract(g,cv.max(b,r))
    z=cv.compare(diff,cv.add(cv.convertScaleAbs(g,alpha=.24),4),cv.CMP_LE)
    z=cv.morphologyEx(z,cv.MORPH_CLOSE,disk(2))
    z=cv.morphologyEx(z,cv.MORPH_OPEN,disk(7))
    n,l,stats,_=cv.connectedComponentsWithStats(z,8)
    ok=stats[:,4]>2500
    ok[0]=False
    z=ok[l].astype(np.uint8)*255
    n,l,stats,_=cv.connectedComponentsWithStats(255-z,8)
    ok=stats[:,4]<850
    ok[0]=False
    z[ok[l]]=255
    return z
def guide():
    cap=cv.VideoCapture(str(video))
    assert cap.get(5)==24 and cap.get(7)==360
    for i in range(360):
        ok,f=cap.read()
        assert ok
        m=make_guide(f)
        assert cv.imwrite(str(d/f'guide/{i:04d}.png'),m)
        if i%60==0:print(i,round(m.mean()/255,3),flush=True)
def run():
    os.environ['HF_HUB_OFFLINE']='1'
    sys.path[:0]=['E:/ComfyUI','E:/ComfyUI/custom_nodes/ComfyUI-MatAnyone2-Local']
    import torch,mama
    import comfy.model_management as mm
    print('device',mm.get_torch_device(),torch.cuda.get_device_name(),flush=True)
    torch.set_num_threads(5)
    cap=cv.VideoCapture(str(video))
    # 64-frame blocks; retain central windows, overlapping by a full context on both sides.
    for start in range(0,360,36):
        end=min(start+36,360)
        if all((d/f'raw/{i:04d}.png').exists() for i in range(start,end)):continue
        a=max(0,start-12); b=min(end+12,360)
        print('BLOCK',a,b,'keep',start,end,flush=True)
        cap.set(1,a)
        frames=np.empty((b-a,1080,1920,3),np.uint8)
        mask=np.empty((b-a,1080,1920),np.uint8)
        for j,i in enumerate(range(a,b)):
            ok,f=cap.read()
            assert ok and int(cap.get(1))==i+1
            frames[j]=cv.cvtColor(f,cv.COLOR_BGR2RGB)
            mask[j]=cv.imread(str(d/f'guide/{i:04d}.png'),0)
        image=torch.from_numpy(frames).float().div_(255)
        guide=torch.from_numpy(mask).float().div_(255)
        del frames,mask
        mat,_=mama.VideoMaMaLocal().run(image,guide,False,16,4,float(os.getenv('ROTO_MP','0.79')),3)
        for i in range(start,end):
            v=mat[i-a].numpy()
            assert np.isfinite(v).all() and v.max()>.75
            assert cv.imwrite(str(d/f'raw/{i:04d}.png'),np.rint(v*65535).astype(np.uint16),[cv.IMWRITE_PNG_COMPRESSION,2])
        del image,guide,mat
        gc.collect();torch.cuda.empty_cache()
    print('completed',flush=True)
if __name__=='__main__':
    if 'guide' in sys.argv:guide()
    if 'run' in sys.argv:run()

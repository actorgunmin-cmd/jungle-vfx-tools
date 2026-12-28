"""CorridorKey 2.0 over the green plate (copy of Roto/corridor.py, output inside AE/third only).
HINT=a : the VideoMaMa alpha of Roto/alpha as hint (hint_quality .86), as before
HINT=b : only the eroded core of that alpha as hint (hint_quality HQ, default .5): the contour is left to the keyer
usage: python corridor.py <lo> <hi> [outdir name]      -> AE/third/<outdir>/NNNN.png, 16 bit RGBA straight, despilled"""
from pathlib import Path
import sys,os,time,importlib.util,cv2 as cv,numpy as np
for k in ['TRANSFORMERS_OFFLINE','HF_HUB_OFFLINE']:os.environ[k]='1'
os.environ['CORRIDORKEY2_NO_DOWNLOAD']='1'
R3=Path('E:/GreenScreen_3D');RO=R3/'Roto';TH=R3/'AE/third';video=R3/'Rope_Action_1080p_15s.mp4'
p=Path('E:/ComfyUI');sys.path.insert(0,str(p))
import folder_paths
(TH/'temp').mkdir(exist_ok=True);folder_paths.set_temp_directory(str(TH/'temp'))
import torch
torch.set_num_threads(6)
f=p/'custom_nodes/ComfyUI-CorridorKey2/__init__.py';spec=importlib.util.spec_from_file_location('cklocal',f);ck=importlib.util.module_from_spec(spec);sys.modules['cklocal']=ck;spec.loader.exec_module(ck)
from cklocal.corridor_key2.processor import KeySettings,key_tensors
HINT=os.environ.get('HINT','a');HQ=float(os.environ.get('HQ','.86' if HINT=='a' else '.5'));ER=int(os.environ.get('ER','12'))
def disk(r):return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
def key(lo,hi,first,end,out):
    cap=cv.VideoCapture(str(video));cap.set(1,lo);rgb=np.empty((hi-lo,1080,1920,3),np.uint8);alpha=np.empty((hi-lo,1080,1920),np.float32)
    for j,i in enumerate(range(lo,hi)):
        ok,frame=cap.read();assert ok and int(cap.get(1))==i+1
        rgb[j]=cv.cvtColor(frame,cv.COLOR_BGR2RGB);a=cv.imread(str(RO/f'alpha/{i:04d}.png'),-1).astype(np.float32)/65535
        if HINT=='b':a=cv.GaussianBlur(cv.erode((a>.9).astype(np.float32),disk(ER)),(0,0),1.5)
        alpha[j]=a
    opt=KeySettings(hint_quality=HQ,carry_hint=os.environ.get('CARRY')=='1',despill_strength=.72,window=os.environ.get('CK_WINDOW','8/4'),low_vram=os.environ.get('CK_LOW')=='1')
    t=time.time();torch.cuda.reset_peak_memory_stats()
    o=key_tensors(torch.from_numpy(rgb).float().div_(255),torch.from_numpy(alpha),opt,needed={'cutout'})[-1]
    print('CK',lo,hi,'%.1f s/frame'%((time.time()-t)/(hi-lo)),'peak %.1f GB'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
    for i in range(first,end):
        data=o[i-lo].numpy();assert np.isfinite(data).all();data=np.rint(np.clip(data,0,1)*65535).astype(np.uint16)
        # rig and rope lines far from the body stay out, as in the earlier matte
        ex=cv.imread(str(R3/f'RigQA/exclude/{i:04d}.png'),0);g=cv.imread(str(RO/f'guide/{i:04d}.png'),0)
        if ex is not None and g is not None:data[(ex>0)&(g==0)]=0
        data[data[:,:,3]<64]=0
        assert cv.imwrite(str(out/f'{i:04d}.png'),cv.cvtColor(data,cv.COLOR_RGBA2BGRA),[cv.IMWRITE_PNG_COMPRESSION,2])
if __name__=='__main__':
    lo,hi=int(sys.argv[1]),int(sys.argv[2]);out=TH/(sys.argv[3] if len(sys.argv)>3 else 'ck');out.mkdir(exist_ok=True)
    import subprocess
    def free():
        try:u=int(subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0]);return u
        except Exception:return 99999
    blocks=list(range(lo,hi,32));order=[int(x) for x in os.environ.get('ORDER','').split(',') if x];blocks=[b for b in order if b in blocks]+[b for b in blocks if b not in order]
    for i in blocks:
        e=min(i+32,hi)
        if all((out/f'{j:04d}.png').exists() for j in range(i,e)):continue
        n=0
        while free()>int(os.environ.get('GPUMAX','10500')) or (TH/'HOLD_CK').exists():      # the card is shared: wait until 5.5 GB are free, one block (about a minute) at a time
            if n%20==0:print('waiting for the GPU',free(),'MiB used',time.strftime('%H:%M:%S'),flush=True)
            n+=1;time.sleep(15)
        key(max(0,i-4),min(e+4,360),i,e,out)
    print('done',flush=True)

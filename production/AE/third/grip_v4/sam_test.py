"""SAM 3.1 (local ComfyUI, read only) on the arm crop: which words find hand+forearm / sleeve / rope"""
import sys,os;sys.path.insert(0,'E:/ComfyUI');sys.argv=sys.argv[:1];sys.dont_write_bytecode=True
import torch,cv2,numpy as np,comfy.sd
from comfy_extras.nodes_sam3 import SAM3_Detect,_extract_text_prompts
R='E:/GreenScreen_3D/';TH=R+'AE/third/'
def ropex(i):
    a=cv2.imread(f'{R}CableLock/rgba/{i:04d}.png',-1)[...,3].astype('f4');xs=np.arange(a.shape[1]);y=np.where(a.sum(1)>255*8)[0];y=y[y<560];
    q=np.polyfit(y,[(a[k]*xs).sum()/a[k].sum() for k in y],1);return q
def crop(i):
    q=ropex(i);x=int(np.clip(q[1]-330,0,1920-620));return x
if __name__=='__main__':
    ck='E:/ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors'
    with torch.inference_mode():
        m,clip,*_=comfy.sd.load_checkpoint_guess_config(ck,output_vae=False,output_clip=True)
        words=['hand and bare forearm','hand','bare skin of the arm','jacket sleeve','rope'];rows=[]
        conds=[clip.encode_from_tokens_scheduled(clip.tokenize(w)) for w in words]
        for i in (0,36,60,116,124,178,220,243,300,342):
            x=crop(i);im=cv2.imread(f'{TH}platef/{i:04d}.png')[0:620,x:x+620];t=torch.from_numpy(im[...,::-1].copy()).float()[None]/255;r=[im]
            for w,c in zip(words,conds):
                o=SAM3_Detect.execute(m,t,conditioning=c,threshold=.35,refine_iterations=1,individual_masks=False).result;M=o[0][0].cpu().numpy()[...,None];s=[round(b['score'],2) for b in o[1][0]];v=(im*(.35+.65*M)).astype('u1');cv2.putText(v,f'{i} {w[:16]} {s}',(8,600),0,.8,(255,255,255),2);r.append(v)
            rows.append(np.hstack([cv2.resize(z,(400,400),interpolation=cv2.INTER_AREA) for z in r]))
        cv2.imwrite(TH+'grip_v4/look/sam_a.jpg',np.vstack(rows[:5]));cv2.imwrite(TH+'grip_v4/look/sam_b.jpg',np.vstack(rows[5:]));print(torch.cuda.max_memory_allocated()/1e9)

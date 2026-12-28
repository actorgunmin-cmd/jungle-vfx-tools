"""rifle mask, SAM 3.1 (local ComfyUI model, read only).  sam_gun.py test | sam_gun.py 0,36,...   -> mask/####.png (rifle, 8 bit)"""
import sys,os;sys.path.insert(0,'E:/ComfyUI');A=sys.argv[1];sys.argv=sys.argv[:1];sys.dont_write_bytecode=True
import torch,cv2,numpy as np,comfy.sd,time
from comfy_extras.nodes_sam3 import SAM3_Detect
TH='E:/GreenScreen_3D/AE/third/'
W=['rifle','gun','weapon with scope'] if A=='test' else ['rifle']
ids=[36,115,150,178,223,226,230,233,236,300] if A=='test' else ([k for r in A.split(',') for k in (range(*map(int,r.split(':'))) if ':' in r else [int(r)])])
with torch.inference_mode():
    m,clip,*_=comfy.sd.load_checkpoint_guess_config('E:/ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors',output_vae=False,output_clip=True)
    print('LOADED',round(torch.cuda.memory_reserved()/2**30,2),'GB reserved',flush=True)
    cd=[clip.encode_from_tokens_scheduled(clip.tokenize(w)) for w in W];rows=[];os.makedirs(TH+'weapon_v4/mask_raw',exist_ok=True)
    for i in ids:
        if A!='test' and os.path.exists(f'{TH}weapon_v4/mask_raw/{i:04d}.png'):continue
        t0=time.time();im=cv2.imread(f'{TH}platef/{i:04d}.png');t=torch.from_numpy(im[...,::-1].copy()).float()[None]/255;r=[]
        for w,c in zip(W,cd):
            o=SAM3_Detect.execute(m,t,conditioning=c,threshold=.3,refine_iterations=1,individual_masks=False).result;M=o[0][0].cpu().float().numpy();s=[round(b['score'],2) for b in o[1][0]]
            if A!='test':cv2.imwrite(f'{TH}weapon_v4/mask_raw/{i:04d}.png',(M*255).astype('u1'));print(i,s,int((M>.5).sum()),round(time.time()-t0,2),flush=True);continue
            v=(im*.35+im*.65*M[...,None]).astype('u1');v=cv2.resize(v,(640,360),interpolation=cv2.INTER_AREA);cv2.putText(v,f'{i} {w} {s}',(6,350),0,.6,(255,255,255),2);r.append(v)
        if A=='test':rows.append(np.hstack(r))
    if A=='test':h=len(rows)//2;cv2.imwrite(TH+'weapon_v4/look/sam.jpg',np.hstack([np.vstack(rows[:h]),np.vstack(rows[h:])]))

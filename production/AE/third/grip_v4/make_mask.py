"""grip_v4/mask/####.png : R = bare skin of the raised arm (hand, forearm, hole at the elbow), G = its sleeve, B = rope.  SAM 3.1, one 620 px crop a frame, image encoder once a frame.
Reads platef and CableLock only. usage: python make_mask.py 0:72,100:260,288:360   (frames that exist are skipped unless FORCE=1)"""
import sys,os,time;FR=sys.argv[1] if len(sys.argv)>1 else '0:72,100:260,288:360'
from sam_test import *;from sam_test import _extract_text_prompts
import comfy.model_management as MM,gc
ids=[k for p in FR.split(',') for k in range(*map(int,p.split(':')))];ids=[i for i in ids if os.environ.get('FORCE') or not os.path.exists(f'{TH}grip_v4/mask_raw/{i:04d}.png')]
def one(M,E,i,dt):
    x=crop(i);im=cv2.imread(f'{TH}platef/{i:04d}.png')[0:620,x:x+620];t=torch.from_numpy(cv2.resize(im,(1008,1008),interpolation=cv2.INTER_CUBIC)[...,::-1].copy()).cuda().to(dt).permute(2,0,1)[None]/255
    bb=M.detector.backbone['vision_backbone'];tr=bb.trunk(t);_,_,tf,_=bb(t,tracker_mode='interactive',cached_trunk=tr,tracker_only=True);f=tf[-1];B,C,h,w=f.shape;nm=getattr(M.tracker,'interactivity_no_mem_embed',None);nm=getattr(M.tracker,'no_mem_embed',None) if nm is None else nm
    f=(f.flatten(2).permute(0,2,1)+nm.to(f)).view(B,h,w,C).permute(0,3,1,2);o=np.zeros((1080,1920,3),'u1');s=[]
    for k,(e,m) in enumerate(E):
        d=M.detector.forward_from_trunk(tr,e,m);p=d['scores'][0].float().flatten().sigmoid();j=int(p.argmax());s.append(float(p[j]))
        if s[-1]<.3:continue
        g=torch.nn.functional.interpolate(d['masks'][0].reshape(-1,*d['masks'].shape[-2:])[j][None,None].float(),size=(1008,1008),mode='bilinear').to(dt)
        r=M.tracker._forward_sam_heads(backbone_features=f,point_inputs=None,mask_inputs=g,box_inputs=None,high_res_features=list(tf[:-1]),multimask_output=False)[1]
        o[0:620,x:x+620,2-k]=(torch.nn.functional.interpolate(r.float(),size=(620,620),mode='bilinear',antialias=True)[0,0]>0).byte().cpu().numpy()*255
    cv2.imwrite(f'{TH}grip_v4/mask_raw/{i:04d}.png',o);return x,s,o
with torch.inference_mode():
    m,clip,*_=comfy.sd.load_checkpoint_guess_config('E:/ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors',output_vae=False,output_clip=True);dt=m.model.get_dtype()
    E=[_extract_text_prompts(clip.encode_from_tokens_scheduled(clip.tokenize(w)),'cuda',dt)[0][:2] for w in('bare skin of the arm','jacket sleeve','rope')];MM.load_model_gpu(m);M=m.model.diffusion_model
    rz=M.detector.backbone['language_backbone']['resizer'];E=[(rz(e),q.bool()) for e,q in E];del clip;gc.collect();MM.soft_empty_cache();log=open(TH+'grip_v4/mask_log.csv','a');t0=time.time()
    print('loaded',round(torch.cuda.max_memory_allocated()/2**30,2),'GB',flush=True)
    for i in ids:
        for k in range(20):
            try:x,s,o=one(M,E,i,dt);break
            except (torch.OutOfMemoryError,torch.AcceleratorError) as e:print('wait for memory',i,flush=True);torch.cuda.empty_cache();time.sleep(6)
        print(i,round(time.time()-t0,1),flush=True) if i%20==0 or len(ids)<9 else None
        log.write(f"{i},{x},"+','.join(f'{v:.2f}' for v in s)+f",{int((o[...,2]>0).sum())},{int((o[...,1]>0).sum())}\n");log.flush()
print('done',len(ids),round(time.time()-t0,1),flush=True)
os._exit(0)

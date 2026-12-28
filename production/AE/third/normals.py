"""Surface normals of the actor from the plate, MoGe-2 (local file, ComfyUI's own loader).  normals.py <frames|a:b>
-> AE/third/normals/NNNN.npz  n: int8 camera normals (x right, y down, z away), 960x540; d: float16 depth (model scale, not metres). Read only: AE/stable/roto"""
import sys,os,time,numpy as np,cv2
A=sys.argv[1:];sys.argv=sys.argv[:1];sys.path.insert(0,'E:/ComfyUI');os.chdir('E:/ComfyUI')
import torch,comfy.utils
from comfy.ldm.moge.model import MoGeModel
R='E:/GreenScreen_3D/';O=R+'AE/third/normals/';os.makedirs(O,exist_ok=True)
ids=list(range(*map(int,A[0].split(':')))) if ':' in A[0] else [int(x) for x in A[0].split(',')]
m=MoGeModel(comfy.utils.load_torch_file('E:/ComfyUI/models/geometry_estimation/moge_2_vitl_normal_fp16.safetensors',safe_load=True));print('MoGe',m.version,flush=True)
with torch.inference_mode():
    for i in ids:
        f=O+f'{i:04d}.npz'
        if os.path.exists(f):continue
        t=time.time();q=cv2.imread(R+f'AE/stable/roto/{i:04d}.png',-1).astype('f4')/255;a=q[...,3:];im=q[...,2::-1]*a+.35*(1-a)
        r=m.infer(torch.from_numpy(im).permute(2,0,1)[None],resolution_level=9,fov_x=28.84,apply_mask=False)
        n=torch.nn.functional.interpolate(r['normal'].permute(0,3,1,2),size=(540,960),mode='area')[0].permute(1,2,0);n=torch.nn.functional.normalize(n,dim=-1)
        d=torch.nn.functional.interpolate(r['depth'][None],size=(540,960),mode='area')[0,0]
        np.savez_compressed(f+'.part.npz',n=(n.cpu().numpy()*127).round().astype('i1'),d=d.cpu().numpy().astype('f2'));os.replace(f+'.part.npz',f);print('NORMAL',i,round(time.time()-t,2),flush=True)

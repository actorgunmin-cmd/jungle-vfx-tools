# blender -b Axolotl_Flight.blend -t N -P render.py -- outdir samples pct frames...   (raw linear crops + json)
import ctypes,os; ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x20 if os.environ.get("GPU") else 0x4000)
import sys,os,json,time; sys.dont_write_bytecode=True
import bpy,numpy as np
from pathlib import Path
a=sys.argv[sys.argv.index('--')+1:]; O=Path(a[0]).resolve(); O.mkdir(parents=True,exist_ok=True); S=bpy.context.scene; r=S.render
r.resolution_percentage=int(a[2])
if int(a[2])==133: r.resolution_x,r.resolution_y,r.resolution_percentage=2560,1440,100      # 납품 2560x1440
r.threads_mode='FIXED';r.threads=int(os.environ.get('THR','3'));S.cycles.device='CPU';r.use_persistent_data=True; S.cycles.samples=int(a[1]); S.cycles.use_adaptive_sampling=True; S.cycles.adaptive_threshold=.02; S.cycles.max_bounces=5;S.cycles.diffuse_bounces=2;S.cycles.glossy_bounces=3;S.cycles.transmission_bounces=3; S.cycles.use_denoising=True; S.cycles.seed=3;S.cycles.denoiser='OPENIMAGEDENOISE';S.cycles.denoising_use_gpu=False
F_=list(map(int,a[3:])); S.frame_start,S.frame_end=min(F_)+1,max(F_)+1      # 필요한 프레임만 조명 키
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'scripts')]; from conv import conv
FOC,DIST=3744.8519,37.448519
if os.environ.get('GPU'):
    P_=bpy.context.preferences.addons['cycles'].preferences; P_.compute_device_type='OPTIX'; P_.refresh_devices()
    for d_ in P_.devices: d_.use=d_.type=='OPTIX'
    S.cycles.device='GPU'; S.cycles.denoising_use_gpu=True; print('DEV',[(d_.name,d_.type,d_.use) for d_ in P_.devices])
if os.environ.get('RL','leap')=='leap' and S.objects['Flight_Rig'].get('Act_leap')!='A6':raise RuntimeError('Bake the expression rig first, python run.py build expression')
if os.environ.get('CLAY'):
    import clay; clay.apply(); S.cycles.max_bounces=1
elif os.environ.get('CINE'):
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import importlib; cinema=importlib.import_module(os.environ.get('CINEMOD','cinema')); cinema.apply(**json.loads(os.environ.get('CINE') if os.environ.get('CINE')!='1' else '{}'))
else:
    import relight; relight.apply(os.environ.get('RL','leap'),**json.loads(os.environ.get('RLP','{}')))
print('SOURCE',bpy.data.filepath,'EXPRESSION',S.objects['Flight_Rig'].get('Act_leap'),'CPU',S.render.threads,flush=True)
import tuck
ML=bool(os.environ.get('LAYERS'))
if ML: r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.exr_codec='ZIP'; S.view_layers[0].use_pass_emit=True; S.view_layers[0].use_pass_z=True; S.view_layers[0].cycles.denoising_store_passes=False
def bbox():
    dg=bpy.context.evaluated_depsgraph_get(); P=[]
    for o in S.objects:
        if o.type=='MESH' and not o.hide_render and 'Rope' not in o.name and not o.name.startswith('ACTOR_') and not(o.parent and o.parent.name=='CROWN_SOCKET' and 220<S.frame_current<285):
            e=o.evaluated_get(dg); m=e.data; c=np.empty(len(m.vertices)*3,'f'); m.vertices.foreach_get('co',c); M=np.array(e.matrix_world); P.append(c.reshape(-1,3)@M[:3,:3].T+M[:3,3])
    P=np.vstack(P); d=P[:,1]+DIST; return np.stack([960+FOC*P[:,0]/d,540-FOC*P[:,2]/d],1)
for i in map(int,a[3:]):
    dst=O/f'{i:04d}.exr'; js=O/f'{i:04d}.json'
    if js.exists(): continue
    if os.environ.get('CLAIM'):
        try: os.close(os.open(str(O/f'{i:04d}.lock'),os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
    if os.environ.get('SH'):
        if S.animation_data: S.animation_data_clear()
        r.motion_blur_shutter=float(os.environ['SH']) if os.environ['SH']!='json' else json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'shut.json')))[str(i)]
    t=time.time(); B=[]
    if i<=142 or i>=214: S.frame_set(i+1); tuck.tuck()
    for s in(-.2,.2): S.frame_set(i+1 if s>0 else i,subframe=s if s>0 else .8); B.append(bbox())
    S.frame_set(i+1); B.append(bbox()); X=np.vstack(B); dof=max(0.,3.3*(37.448519/max(.5,float(S.objects['CTRL_Lights'].matrix_world.translation.y+DIST))-1)); lo=np.floor(X.min(0)-8-dof); hi=np.ceil(X.max(0)+8+dof); full=[float(q) for q in(*X.min(0),*X.max(0))]
    x0,y0=np.maximum(lo,0); x1,y1=np.minimum(hi,[1920,1080]); info=dict(i=i,full=full,samples=S.cycles.samples,expression='A6',shutter=float(r.motion_blur_shutter),empty=bool(x1-x0<2 or y1-y0<2))
    if not info['empty']:
        p=r.resolution_x*r.resolution_percentage/192000; x0,y0=[int(np.floor(q*p)/p) for q in(x0,y0)]
        r.use_border=r.use_crop_to_border=True; X0,Y0=int(round(x0*p)),int(round(y0*p)); r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=(X0+.25)/(1920*p),min(1,x1/1920),max(0,1-y1/1080),min(1,1-(Y0-.25)/(1080*p))      # 소수 오차로 한 픽셀 밀리지 않게
        r.filepath=str(O/f'tmp_{i:04d}.exr'); bpy.ops.render.render(write_still=True); Path(r.filepath).replace(dst)
        if ML:
            import exr; Z=exr.read(dst); k=lambda e:next(v for n,v in Z.items() if n.endswith(e)); np.save(dst.with_suffix('.npy'),np.stack([k('Combined.'+c) for c in 'RGBA'],-1).astype('f2')); np.savez_compressed(O/f'{i:04d}_x.npz',emit=np.stack([k(next(e for e in('Emission.','Emit.') if any(e in n for n in Z))+c) for c in 'RGB'],-1).astype('f2'),depth=(k('Depth.Z' if any(n.endswith('Depth.Z') for n in Z) else 'Depth.V')*2.3/37.448519).astype('f2')); dst.unlink()
        else: conv(dst)
        info['origin']=[X0,Y0]
    info['sec']=time.time()-t; js.write_text(json.dumps(info)); print('AXO',i,round(info['sec'],1),flush=True)

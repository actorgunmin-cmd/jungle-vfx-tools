# blender -b Axolotl_End.blend -t N -P render_end.py -- outdir samples pct frames...   CPU only. LAYER=all|axo|fly (the other one is a holdout that still shades and lights)
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
import sys,os,json,time; sys.dont_write_bytecode=True
import bpy,numpy as np
from pathlib import Path
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../scripts']; from conv import conv; import cinema
a=sys.argv[sys.argv.index('--')+1:]; O=Path(H).parent/'raw'/a[0]; O.mkdir(parents=True,exist_ok=True); S=bpy.context.scene; r=S.render; LAY=os.environ.get('LAYER','all'); FOC,DIST=3744.8519,37.448519
cinema.apply(**json.loads(os.environ.get('CINE','{}')))
c=S.cycles; c.device='CPU'; c.samples=int(a[1]); c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.max_bounces=4; c.diffuse_bounces=2; c.glossy_bounces=2; c.transparent_max_bounces=4; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_use_gpu=False; c.seed=3
r.resolution_percentage=int(a[2]); r.threads_mode='FIXED'; r.threads=bpy.app.driver_namespace.get('n',0) or int(os.environ.get('THR','2')); r.use_persistent_data=True; r.film_transparent=True
if S.animation_data: S.animation_data_clear()
r.use_motion_blur=True; r.motion_blur_shutter=float(os.environ.get('SH','.24'))
fly=[o for o in S.objects if o.get('FLY') and o.type=='MESH']; axo=[o for o in S.objects if o.type=='MESH' and not o.get('FLY') and not o.is_holdout and not o.hide_render]
for o in S.objects:
    if 'Rope' in o.name and o.type=='MESH': o.hide_render=True
axo=[o for o in axo if not o.hide_render]
if LAY!='all':
    for o in(fly if LAY=='axo' else axo): o.is_holdout=True
for o in fly:
    for s in o.material_slots:
        for n in s.material.node_tree.nodes:
            if n.type=='BSDF_PRINCIPLED' and 'membrane' in s.material.name: n.inputs['Emission Strength'].default_value=float(os.environ.get('FEM','.22'))
# the butterfly keeps its own cold key and falls edge from Ride/build.py, linked to it alone; the shared amber key, teal rim and fill of the axolotl reach both
from mathutils import Vector
CL=bpy.data.collections.new('FLY_ONLY'); [CL.objects.link(o) for o in fly]; root=next(o for o in S.objects if o.name.startswith('RIDE_CONTACT')); g=float(os.environ.get('FLG','.55'))
FL=[]
for n,off,tg,col,e,z in(('Cool key',(1.6,-1.3,4.3),(.32,0.,.04),(.26,.66,1.),164.,3.15),('Cold edge',(2.13,2.3,1.25),(1.,.03,.15),(.044,.706,1.),234.,2.06)):
    L=bpy.data.lights.new('F_'+n,'AREA'); L.color=col; L.energy=e*g; L.shape='DISK'; L.size=z; o=bpy.data.objects.new('F_'+n,L); S.collection.objects.link(o); o.rotation_euler=(Vector(tg)-Vector(off)).to_track_quat('-Z','Y').to_euler(); o.visible_camera=False; o.light_linking.receiver_collection=CL; c_=o.constraints.new('COPY_LOCATION'); c_.target=root; c_.use_offset=True; o.location=off; FL.append(o)
ML=bool(os.environ.get('LAYERS'))
if ML:
    import exr; from mm3 import fid
    V=S.view_layers[0]; V.use_pass_emit=True; V.use_pass_z=True; V.use_pass_cryptomatte_object=True; V.pass_cryptomatte_depth=4; r.image_settings.media_type='MULTI_LAYER_IMAGE'; r.image_settings.file_format='OPEN_EXR_MULTILAYER'; r.image_settings.exr_codec='ZIP'
    ID=np.array([fid(o.name) for o in fly],'f')
def split(p):
    Z=exr.read(p); k=lambda e:next(v for n,v in Z.items() if n.endswith(e)); C=np.stack([k('Combined.'+c) for c in 'RGBA'],-1); em=next(e for e in('Emission.','Emit.') if any(e in n for n in Z)); E=np.stack([k(em+c) for c in 'RGB'],-1); d=k('Depth.Z' if any(n.endswith('Depth.Z') for n in Z) else 'Depth.V')*2.3/37.448519
    f=np.zeros(C.shape[:2],'f'); t=f.copy()
    for l in('00','01'):
        q=[k('CryptoObject'+l+'.'+c) for c in 'RGBA'] if any(n.endswith('CryptoObject'+l+'.R') for n in Z) else [k('CryptoObject'+l+'.'+c) for c in 'rgba']
        for a,b in((0,1),(2,3)): f+=np.isin(q[a],ID)*q[b]; t+=(q[a]!=0)*q[b]
    np.save(p.with_suffix('.npy'),C.astype('f2')); np.savez_compressed(str(p)[:-4]+'_x.npz',emit=E.astype('f2'),depth=d.astype('f2'),fly=f.astype('f2'),cov=t.astype('f2')); p.unlink()
if not ML: r.image_settings.file_format='OPEN_EXR'; r.image_settings.color_mode='RGBA'; r.image_settings.color_depth='16'
def box():
    dg=bpy.context.evaluated_depsgraph_get(); P=[]
    for o in fly+axo:
        e=o.evaluated_get(dg); m=e.data; v=np.empty(len(m.vertices)*3,'f'); m.vertices.foreach_get('co',v); M=np.array(e.matrix_world); P.append(v.reshape(-1,3)@M[:3,:3].T+M[:3,3])
    P=np.vstack(P); d=P[:,1]+DIST; return np.stack([960+FOC*P[:,0]/d,540-FOC*P[:,2]/d],1)
for i in map(int,a[3:]):
    dst=O/f'{i:04d}.exr'; js=O/f'{i:04d}.json'
    if js.exists(): continue
    
    try: os.close(os.open(str(O/f'{i:04d}.lock'),os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    t=time.time(); B=[]
    for f,s in((i,.8),(i+1,.2),(i+1,0.)): S.frame_set(f,subframe=s); B.append(box())
    X=np.vstack(B); lo=np.floor(X.min(0)-10); hi=np.ceil(X.max(0)+10); x0,y0=np.maximum(lo,0); x1,y1=np.minimum(hi,[1920,1080]); info=dict(i=i,full=[float(q) for q in(*X.min(0),*X.max(0))],empty=bool(x1-x0<8 or y1-y0<8),samples=c.samples,layer=LAY)
    if not info['empty']:
        p=r.resolution_percentage/100; x0,y0=[int(np.floor(q*p)/p) for q in(x0,y0)]; r.use_border=r.use_crop_to_border=True; r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=x0/1920,x1/1920,1-y1/1080,1-y0/1080
        r.filepath=str(O/f'tmp_{i:04d}.exr'); bpy.ops.render.render(write_still=True); Path(r.filepath).replace(dst); (split if ML else conv)(dst); info['origin']=[int(round(r.border_min_x*1920*p)),int(round((1-r.border_max_y)*1080*p))]
    info['sec']=time.time()-t; js.write_text(json.dumps(info)); print('AXO',i,round(info['sec'],1),info['full'],flush=True)

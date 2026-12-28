"""blender -b RightHero/RightHero.blend -t N -P RightHero/render.py -- OUT SPP PCT CPU|GPU [plant|all] frames|lo:hi:step
Same film, shutter (.37), lens and colour as AE/render_rain.py fg. Straight RGBA, 0-based. Resumable."""
import bpy,sys,time,os
from pathlib import Path
R=Path('E:/GreenScreen_3D/RightHero');a=sys.argv[sys.argv.index('--')+1:];dst=R/a[0];dst.mkdir(parents=True,exist_ok=True)
s=bpy.context.scene;r=s.render;c=s.cycles;s.camera=bpy.data.objects['CAM_TRACK_360'];r.engine='CYCLES'
r.resolution_x,r.resolution_y,r.resolution_percentage=1920,1080,int(a[2]);c.samples=int(a[1])
if a[3]=='GPU':
    p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.get_devices()
    for d in p.devices:d.use=d.type=='OPTIX'
    c.device='GPU'
else:c.device='CPU'
if a[4]=='plant':
    for l in s.view_layers['FG'].layer_collection.children:
        if l.name=='ATMOS_Spores_Drops':l.exclude=True
r.use_persistent_data=True;r.film_transparent=True;c.use_denoising=True;c.use_adaptive_sampling=True;c.adaptive_threshold=.02;c.use_animated_seed=False
c.max_bounces=6;c.diffuse_bounces=2;c.glossy_bounces=2;c.transmission_bounces=4;r.use_motion_blur=True;r.motion_blur_shutter=.37
im=r.image_settings
if hasattr(im,'media_type'):im.media_type='IMAGE'
im.file_format='PNG';im.color_mode='RGBA';im.color_depth='8';im.compression=15
F=[]
for q in a[5:]:F+=list(range(*map(int,q.split(':')))) if ':' in q else [int(q)]
for i in F:
    if (R/'PAUSE').exists():print('PAUSED');break
    fn=dst/f'{i:04d}.png'
    if fn.is_file() and fn.stat().st_size>5000:continue
    t=time.time();s.frame_set(i+1);r.filepath=str(dst/f'part_{i:04d}.png');bpy.ops.render.render(write_still=True);os.replace(r.filepath,fn);print('RIGHTHERO',i,round(time.time()-t,1),flush=True)

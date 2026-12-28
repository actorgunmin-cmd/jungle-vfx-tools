"""blender -b POV.blend -P render_pov.py -- LAYERS SHOTS [device=OPTIX|CPU] [spp] [pct] [out] [frames]
LAYERS POV_BG,POV_NEAR   SHOTS A,B   frames = optional comma list of SOURCE indices (0-based). Files are named by source index."""
import bpy,sys,os,time
a=sys.argv[sys.argv.index('--')+1:]+['']*7;s=bpy.context.scene;r=s.render;dev=a[2] or 'OPTIX'
if dev=='OPTIX':
    p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.get_devices()
    for d in p.devices:d.use=d.type=='OPTIX'
    s.cycles.device='GPU'
else:s.cycles.device='CPU';r.threads_mode='FIXED';r.threads=3
if a[3]:s.cycles.samples=int(a[3])
if a[4]:r.resolution_percentage=int(a[4])
png=dev=='CPU';im=r.image_settings
if hasattr(im,'media_type'):im.media_type='IMAGE'
im.file_format='PNG' if png else 'OPEN_EXR';im.color_mode='RGBA';im.color_depth='8' if png else '16'
if not png:im.exr_codec='DWAA'
r.use_compositing=False;r.use_sequencer=False
if os.environ.get('CROP'):   # diagnostic: CROP=x0,y0,x1,y1 in 1920x1080 px (top-left origin), full-res region
    c=[float(v) for v in os.environ['CROP'].split(',')];r.use_border=r.use_crop_to_border=True;r.border_min_x,r.border_max_x=c[0]/1920,c[2]/1920;r.border_min_y,r.border_max_y=1-c[3]/1080,1-c[1]/1080
if os.environ.get('CLAY'):   # diagnostic: no fog/mist, flat light
    bpy.data.objects['POV_Mist_Volume'].hide_render=True;s.cycles.use_denoising=True
    for n in bpy.data.node_groups['JUNGLE_FOG'].nodes:
        if n.type=='MIX_SHADER':
            for l in list(n.inputs[0].links):bpy.data.node_groups['JUNGLE_FOG'].links.remove(l)
            n.inputs[0].default_value=0
    bpy.data.objects['POV_SkyFill'].data.energy=9;bpy.data.objects['POV_SkyFill'].data.use_shadow=False;bpy.data.objects['POV_SkyFill'].data.color=(1,1,1)
root=a[5] or os.path.join(os.path.dirname(bpy.data.filepath),'renders')
for L in a[0].split(','):
    for v in s.view_layers:v.use=v.name==L
    os.makedirs(os.path.join(root,L),exist_ok=True)
    for sh in a[1].split(','):
        rngs={'A':range(72,100),'B':range(260,288)}[sh]
        if a[6]:rngs=[int(x) for x in a[6].split(',') if int(x) in rngs]
        s.camera=bpy.data.objects['CAM_POV_'+sh]
        for i in rngs:
            o=os.path.join(root,L,'%s_%04d.%s'%(L,i,'png' if png else 'exr'))
            if not png and os.path.exists(o) and os.path.getsize(o)>1000:continue
            t=time.time();s.frame_set(i+1);r.filepath=o.replace('.%s'%o[-3:],'.part.'+o[-3:]);bpy.ops.render.render(write_still=True);os.replace(r.filepath,o);print('FRAME',L,i,'%.1fs'%(time.time()-t),flush=True)

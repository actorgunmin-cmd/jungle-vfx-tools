"""Render canonical plate IDs with CPU Cycles. Resume-safe and atomic."""
import bpy,time,sys,os
from pathlib import Path
R=Path(__file__).resolve().parent
sc=bpy.context.scene
sc.render.threads_mode='FIXED';sc.render.threads=4;sc.cycles.device='CPU'
sc.render.use_persistent_data=True
sc.cycles.samples=16
sc.cycles.max_bounces=1
sc.cycles.use_denoising=True
sc.cycles.denoising_input_passes='RGB_ALBEDO_NORMAL'
sc.cycles.use_adaptive_sampling=True
sc.cycles.adaptive_min_samples=8;sc.cycles.adaptive_threshold=.025
if hasattr(sc.cycles,'denoising_use_gpu'):sc.cycles.denoising_use_gpu=False
sc.cycles.use_light_tree=True
sc.render.resolution_percentage=100
sc.render.filepath='//weapon/'
sc.frame_set(86)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(R/'Liana_POV.blend'))
order=list(dict.fromkeys([85,275,281,93,*range(72,100),*range(260,288)]))
if '--' in sys.argv:order=list(map(int,sys.argv[sys.argv.index('--')+1:]))
(R/'scratch').mkdir(exist_ok=True)
(R/'weapon').mkdir(exist_ok=True)
for i in order:
 t=time.time()
 out=R/f'weapon/{i:04}.png'
 if out.exists():continue
 tmp=R/f'scratch/frame_{i:04}.png'
 sc.frame_set(i+1);sc.render.filepath=str(tmp);bpy.ops.render.render(write_still=True)
 assert tmp.exists()
 tmp.replace(out)
 print('Time',i,round(time.time()-t,1),'s',len(list((R/'weapon').glob('*.png'))),'complete',flush=True)

from pathlib import Path
import sys,bpy,os
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
import append_player as ap
sys.path.insert(0,str(R.parent.parent/'AE'))
import forest_light
s=bpy.context.scene
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['85','267','275']
player,v=ap.attach(s,R/('Player_final.blend' if os.getenv('FINAL') else os.getenv('BLEND','Player_test.blend')))
ap.prepare(s,v,spp=int(os.getenv('SPP',18)),pct=100,threads=int(os.getenv('NUM',2)),bounce=0.)
bpy.context.window.view_layer=v
forest_light.stage(s,player)
s.cycles.device='CPU';s.cycles.denoising_use_gpu=False
rr=s.render
rr.use_border=True;rr.use_crop_to_border=True
rr.border_min_x=0;rr.border_max_x=.288;rr.border_min_y=.32;rr.border_max_y=1
assert rr.resolution_percentage==100 and rr.resolution_x==1920 and rr.resolution_y==1080
for i in map(int,args):
 ap.frame(s,i)
 rr.filepath=str(R/'qa'/f"{os.getenv('PASS','world')}_{i:04}.png")
 bpy.ops.render.render(write_still=True,layer=v.name)

"""blender -b MAP.blend -P animate_camera.py -- DEST.blend
Preserve original camera; add duplicate with rotation/zoom keys per source frame.
"""
import bpy, csv, sys, math
from mathutils import Matrix,Quaternion,Vector
from pathlib import Path
base=Path(__file__).resolve().parent
sc=bpy.context.scene
dest=Path(sys.argv[sys.argv.index('--')+1]).resolve()
assert not dest.exists()
rows=list(csv.DictReader(open(base/'camera_360.csv')))
src=sc.camera
sc.frame_set(181)
pose=src.matrix_world.copy()
new=src.copy();new.data=src.data.copy();new.name='CAM | Jungle 24fps | wall solve'
new.animation_data_clear();new.data.animation_data_clear()
new.parent=None
new.constraints.clear()
new.matrix_world=pose
new.rotation_mode='QUATERNION'
sc.collection.objects.link(new)
sc.camera=new; sc.frame_start=1;sc.frame_end=360;sc.render.fps=24;sc.render.fps_base=1.
sc.render.resolution_x=1920;sc.render.resolution_y=1080;sc.render.resolution_percentage=100
sc.render.pixel_aspect_x=sc.render.pixel_aspect_y=1
q0=pose.to_quaternion()
f0=1920*src.data.lens/src.data.sensor_width
for row in rows:
    f=int(row['blender_f1'])
    q=Quaternion(tuple(float(row[k]) for k in ('blender_local_qw','qx','qy','qz')))
    lensRatio=float(row['fit_focal_px'])/float(rows[180]['fit_focal_px'])
    # Correct the central pan if the set was dressed through a different lens.
    if abs(f0-3744.85)>30:
        ray=q @ Vector((0,0,-1))
        s=3744.85/f0
        q=ray.rotation_difference(Vector((ray.x*s,ray.y*s,ray.z)).normalized()) @ q
    new.rotation_quaternion=q0@q
    new.keyframe_insert(data_path='rotation_quaternion',frame=f)
    new.data.lens=src.data.lens*lensRatio
    new.data.keyframe_insert(data_path='lens',frame=f)
new['tracking_note']='Plate 0-359 = Blender 1-360. Optical rotation and scale approximation, no translation.'
new['reference_focal_px']=f0
for f,label in [(1,'IN'),(147,'Left'),(181,'Canopy'),(244,'Right'),(360,'OUT')]:
    sc.timeline_markers.new(label,frame=f)
sc.frame_set(181)
print('Camera match',f0,'px',new.name, new.data.lens, 'mm',flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=True)


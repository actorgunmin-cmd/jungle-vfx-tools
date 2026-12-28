import bpy,sys
from mathutils import Vector as V
from pathlib import Path
D=Path(__file__).resolve().parent
sc=bpy.context.scene;cam=sc.camera
sc.render.threads_mode='FIXED';sc.render.threads=3;sc.cycles.device='CPU'
sc.cycles.samples=10;sc.render.resolution_percentage=100
def photo(name,i,where,at,lens):
    sc.frame_set(i)
    cam.location=where;cam.rotation_euler=(V(at)-V(where)).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=lens
    sc.render.filepath=str(D/(name+'.png'));bpy.ops.render.render(write_still=True)
photo('Ship_ThreeQuarter',125,(-10.05,-21.137,-1.879),(0,0,.141),64)
photo('Ship_Broadside',233,(0,-22,1.468),(0,0,.254),58)
photo('DeckDetail',149,(-3.147,-8.69,1.877),(-.45,-.56,-.685),51)


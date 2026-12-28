# New read-only Blender session. Original POVset file and original camera are preserved.
from pathlib import Path
old=Path('E:/GreenScreen_3D/BTS/parts/layout/review_layout.py')
exec(compile(old.read_text(encoding='utf8').split("if __name__!='x':")[0],str(old),'exec'),globals())
base_setup=setup
# Object colours are assigned once. Both orbit and frame changes keep them fixed.
import zlib,math
def colour(o,bank=None):
    colors=['98D5C8','B9A4DD','DEABA3','B3D391','E5C88D','DA9FC3','92BADC','A997C6','93BDAB','D49892','B4BE82','8FC9CF','9FA3C8']
    ix=zlib.crc32(o.name.encode('utf8'))
    if bank is None:bank=list(range(len(colors)))
    v=bytes.fromhex(colors[bank[ix%len(bank)]])
    o.color=tuple(((x/255.+.055)/1.055)**2.2 for x in v)+(1.,)
def tune(h):
    h.type='SOLID';h.light='STUDIO';h.studio_light='paint.sl';h.color_type='OBJECT';h.show_cavity=True;h.cavity_type='BOTH'
    h.curvature_ridge_factor=1.12;h.curvature_valley_factor=1.25;h.cavity_ridge_factor=.6;h.cavity_valley_factor=1.13
    h.show_shadows=False;h.show_specular_highlight=True;h.show_object_outline=True;h.object_outline_color=(.055,.044,.073)
    h.background_type='VIEWPORT';h.background_color=(.044,.04,.055)

def prime():
    S.camera=bpy.data.objects['Main lens']
    h=V().shading
    tune(h)
    ovl=V().overlay;ovl.show_floor=False;ovl.show_object_origins=False;ovl.show_cursor=False;ovl.show_axis_x=False;ovl.show_axis_y=False;ovl.show_relationship_lines=False;ovl.show_outline_selected=False;ovl.show_extras=False;ovl.show_text=False
    for o in W.view_layer.objects:
        o.select_set(False)
        if o.type=='MESH':
            n=o.name.lower();colour(o,[0,3,4,9,10,2,7,8] if 'plank' in n else [0,6,9,3,7,12] if 'sail' in n else None)
    ship=bpy.data.objects['PIRATE_ROOT'];ship.select_set(True);W.view_layer.objects.active=ship
    V().clip_end=600;S.camera.data.passepartout_alpha=.84
    S.frame_set(289);cam_view();V().region_3d.view_camera_zoom=23
    yield .6
    say('view',ar('VIEW_3D').width,ar('VIEW_3D').height)
    open(FLAG+'.ready','w').close();bpy.app.timers.register(wait)
def case_main():
    yield .55
    for fr in range(288,346):
        S.frame_set(fr+1);yield .14;ev('pos_'+str(fr))
    yield .6
bpy.app.timers.register(runner(prime(),False),first_interval=1.)
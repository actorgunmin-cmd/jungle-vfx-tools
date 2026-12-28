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
def setup():
    g=base_setup()
    for objs in G.values():
        for o in objs:
            n=o.name
            if 'Canyon' in n:bank=[10]
            elif n.startswith('POV_Fall'):bank=[0,11,6,12]
            elif 'Ground' in n:bank=[7]
            elif 'Pool' in n:bank=[11]
            elif 'Giant' in n or 'Trunk' in n or 'Branch' in n:bank=[5,2,7,1,9]
            elif 'Moss' in n or 'Fern' in n:bank=[3,8,0,10]
            elif 'Bloom' in n or 'Shroom' in n:bank=[2,4,9]
            elif 'Liana' in n:bank=[11,4,5]
            else:bank=[0,1,2,3,4,5,6,7,8,10,12]
            colour(o,bank)
    h=V().shading;tune(h);h.curvature_ridge_factor=.76;h.curvature_valley_factor=.94
    V().overlay.show_text=False
    say('layout solid',h.color_type,h.studio_light)
    return g
def case_main():
    yield 1.;ev('orbit');yield from fly((0,5.2,.2),(58,0,-22),22,5.2);ev('orbit_end');yield .5
    cam=S.camera;q=cam.matrix_world.to_quaternion();l=cam.matrix_world.translation
    ev('into');yield from fly(l+q@Vector((0,0,-1.5)),q,1.5,3.6);cam_view();V().region_3d.view_camera_zoom=27;ev('camview');V().overlay.show_motion_paths=False;yield 2.
    for k in('far','mid','near'):ev('show_'+k);show(k,True);yield 2.6
    yield 1.;ev('all');V().shading.studio_light='studio.sl';yield 2.;ev('ref')
    V().shading.studio_light='paint.sl';yield 1.
    for i in(78,86,94):S.frame_set(i+1);g['pose'](i);yield 1.1;ev('frame_'+str(i))
    yield 1.;ev('end')
bpy.app.timers.register(runner(prime(),False),first_interval=1.)
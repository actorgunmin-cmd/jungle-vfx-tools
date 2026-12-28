from pathlib import Path
p0=Path('E:/GreenScreen_3D/BTS/parts/model/work/axo/review_mdl.py')
exec(compile(p0.read_text(encoding='utf8').split('def prime():')[0],str(p0),'exec'),globals())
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
    p.view.ui_scale=1.25;yield .5;ws('Layout');yield .45
    for t in('PROPERTIES','OUTLINER','DOPESHEET_EDITOR'):
        with ov(ar(t)):say('close',t,bpy.ops.screen.area_close())
        yield .45
    base()
    S.render.film_transparent=False;S.frame_set(157)
    for o in OUT:o.hide_set(True)
    for o in KEEP:
        n=o.name.lower()
        bank=[0,3,4,9,10,2,7,8] if 'plank' in n else [0,6,9,3,7,12] if 'sail' in n else None
        colour(o,bank)
    for o in W.view_layer.objects.selected[:]:o.select_set(False)
    h=sp().shading;tune(h)
    say('solid',h.studio_light,h.color_type,'objects',len(KEEP))
    g_clay(0,0);yield 1.5;wires(False)
    open(FLAG+'.ready','w').close();bpy.app.timers.register(wait)
bpy.app.timers.register(runner(prime(),False),first_interval=1.)

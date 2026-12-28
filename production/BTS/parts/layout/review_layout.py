"""Runs inside its own normal Blender window that has POVset/POV.blend open. Applies in memory the same set-up the final background render used, then looks at it: view changes, eye toggles, frame steps. Never saves."""
import sys,time,os,math,json;sys.path.insert(0,'E:/GreenScreen_3D/BTS/parts/layout')
import bpy,numpy as np
from mathutils import Vector,Matrix,Euler
A=sys.argv[sys.argv.index('--')+1:];CASE,FLAG=A[0],A[1];C=bpy.context;WK='E:/GreenScreen_3D/BTS/parts/layout/work/'
log=open(FLAG+'.log','w',encoding='utf8');T0=time.time()
def say(*a):print(f'{time.time()-T0:.2f}',*a,file=log,flush=True)
p=C.preferences;p.filepaths.use_auto_save_temporary_files=False;p.filepaths.save_version=0;p.use_preferences_save=False;p.view.show_splash=False;p.view.smooth_view=0
W=C.window_manager.windows[0];S=W.scene
def ar(t):L=sorted([a for a in W.screen.areas if a.type==t],key=lambda a:-a.width*a.height);return L[0]
def ov(a):return C.temp_override(window=W,screen=W.screen,area=a,region=[r for r in a.regions if r.type=='WINDOW'][-1])
V=lambda:ar('VIEW_3D').spaces.active
def E(x):return x*x*(3-2*x)
COL=dict(far=(.10,.30,.75,1),mid=(.10,.50,.22,1),near=(.95,.36,.06,1),water=(.25,.75,.95,1))
G={k:[] for k in('base','far','mid','near')}
def setup():
    import setup_set;g=setup_set.setup();say('setup');cam=g['c'];HM=g['HM'];S.camera=cam
    S.frame_start,S.frame_end=73,100
    # the final camera file, written to the camera so that the timeline carries it
    cam.rotation_mode='QUATERNION';q0=None
    for i in range(72,100):
        l,q,_=Matrix(HM[i].tolist()).decompose()
        if q0 and q.dot(q0)<0:q.negate()
        q0=q;cam.location,cam.rotation_quaternion=l,q;cam.keyframe_insert('location',frame=i+1);cam.keyframe_insert('rotation_quaternion',frame=i+1)
    S.frame_set(73);g['pose'](72);M0=np.linalg.inv(HM[72]);vl=W.view_layer
    for o in vl.objects:
        if o.type in('LIGHT','EMPTY','CAMERA'):
            o.hide_set(o!=cam);continue
        if o.hide_render or o.name.startswith(('POV_BloomHalo','BQ_GlowThreads','BQ_GlowVein','BQ_GlowAlgae')):o.hide_set(True);continue
        c=sum((o.matrix_world@Vector(b) for b in o.bound_box),Vector())/8;d=-(M0@np.array([*c,1.]))[2];n=o.name
        if n.startswith(('POV_Canyon','POV_Fall0','POV_Fall1','POV_Fall2','POV_Ground')) or 'Water' in n or 'Pool' in n or 'River' in n:k='base'
        else:k='near' if d<7 else 'mid' if d<15 else 'far'
        o.color=COL['water'] if k=='base' and not n.startswith(('POV_Canyon','POV_Ground')) else COL['far' if k=='base' else k];G[k].append(o)
    say({k:len(v) for k,v in G.items()},[o.name for o in G['base'] if not o.name.startswith('POV_Fall')])
    cam.data.display_size=1.2;cam.data.show_name=False
    sp=V();sp.shading.type='SOLID';sp.shading.light='STUDIO';sp.shading.color_type='OBJECT';sp.shading.show_cavity=True;sp.shading.cavity_type='BOTH';sp.shading.show_shadows=False
    sp.clip_end=400;ovl=sp.overlay;ovl.show_floor=False;ovl.show_axis_x=ovl.show_axis_y=False;ovl.show_relationship_lines=False;ovl.show_cursor=False;ovl.show_object_origins=False;ovl.show_outline_selected=True
    for o in list(vl.objects.selected):o.select_set(False)
    cam.select_set(True);vl.objects.active=cam
    return g
def show(k,on):
    for o in G[k]:o.hide_set(not on)
def shot(n):
    with ov(ar('VIEW_3D')):bpy.ops.screen.screenshot(filepath=WK+n+'.png')
    say('shot',n)
def cam_view():V().region_3d.view_perspective='CAMERA';V().region_3d.view_camera_zoom=14;V().region_3d.view_camera_offset=(0,0)
def persp(loc,rot,dist):
    r=V().region_3d;r.view_perspective='PERSP';r.view_location=loc;r.view_rotation=Euler([math.radians(x) for x in rot]).to_quaternion();r.view_distance=dist
def case_test():
    g=setup();yield 1
    for k in('far','mid','near'):show(k,False)
    persp((1,6,1),(62,0,-38),27);yield 2;shot('t1');persp((1,6,1),(50,0,60),27);yield 1;shot('t2')
    for k in('far','mid','near'):show(k,True);yield 1.;shot('t3'+k)
    cam_view();yield 1.5;shot('t4')
    for k in('far','mid','near'):show(k,False)
    yield 1;shot('t5')
    for k in('far','mid','near'):show(k,True);yield 1.;shot('t6'+k)
    for i in(73,85,99):t=time.time();S.frame_set(i+1);g['pose'](i);yield .5;say('frame',i,time.time()-t);shot('t7_%d'%i)
    if os.environ.get('MAT'):
        V().shading.type='MATERIAL';yield 60;shot('t8');say('material')
def runner(gen,last=True):
    st=[0.]
    def tick():
        try:
            if time.time()<st[0]:return .008
            st[0]=time.time()+(next(gen) or 0);[a.tag_redraw() for a in W.screen.areas];return .012
        except StopIteration:
            if not last:return None
            say('END');open(FLAG+'.end','w').close();return None
        except Exception:
            import traceback;say(traceback.format_exc());open(FLAG+'.end','w').close();return None
    return tick
def fly(loc,rot,dist,sec):
    """move the working view, eased"""
    r=V().region_3d;q0,l0,d0=r.view_rotation.copy(),r.view_location.copy(),r.view_distance;q1=Euler([math.radians(x) for x in rot]).to_quaternion() if not hasattr(rot,'slerp') else rot;t=time.time()
    while 1:
        u=min((time.time()-t)/sec,1);e=E(u);r.view_rotation=q0.slerp(q1,e);r.view_location=l0.lerp(Vector(loc),e);r.view_distance=d0+(dist-d0)*e
        if u>=1:break
        yield 0
g=None
def prime():
    global g
    g=setup();cam=S.camera;cam.data.display_size=2.6;yield .5
    with ov(ar('VIEW_3D')):bpy.ops.object.paths_calculate(display_type='RANGE',range='SCENE')
    cam.motion_path.color=(1,.35,.05);cam.motion_path.use_custom_color=True;cam.motion_path.line_thickness=5;cam.motion_path.lines=True
    cam_view();V().region_3d.view_camera_zoom=27
    for i in range(72,100,9):S.frame_set(i+1);g['pose'](i);yield .1
    S.frame_set(73);g['pose'](72);yield 1.
    for k in('far','mid','near'):show(k,False)
    persp((.2,6.5,.6),(60,0,-52),25);yield 2.
    open(FLAG+'.ready','w').close();bpy.app.timers.register(wait)
def wait():
    if os.path.exists(FLAG+'.go'):global GO;GO=time.time();ev('go');bpy.app.timers.register(runner(case_main()));return None
    return .02
def ev(n):say('EV %.3f'%(time.time()-GO),n)
def case_main():
    yield 1.;ev('orbit');yield from fly((0,5.2,.2),(58,0,-22),22,4.5);ev('orbit_end');yield .6
    cam=S.camera;q=cam.matrix_world.to_quaternion();l=cam.matrix_world.translation
    ev('into');yield from fly(l+q@Vector((0,0,-1.5)),q,1.5,1.8);cam_view();V().region_3d.view_camera_zoom=27;ev('camview');V().overlay.show_motion_paths=False;yield 2.
    for k in('far','mid','near'):ev('show_'+k);show(k,True);yield 4.
    for i in range(72,100):S.frame_set(i+1);g['pose'](i);yield .7;ev('settled_%d'%i);yield .15
    yield 1.;ev('end')
if __name__!='x':
    if CASE=='test':open(FLAG+'.ready','w').close();bpy.app.timers.register(runner(case_test()),first_interval=1.)
    else:bpy.app.timers.register(runner(prime(),False),first_interval=1.)

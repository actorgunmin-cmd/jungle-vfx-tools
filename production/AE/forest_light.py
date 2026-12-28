"""One world, a shared lens response and fixed practical lamps for all first-person layers."""
from pathlib import Path
import bpy,math,sys,numpy as np
from mathutils import Matrix,Vector
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import viewmatch as vm
def transform(s):
    rows=np.loadtxt(D/'head_check.csv',delimiter=',')
    mats={}
    for row in rows:
        i=int(row[0]);m=Matrix(row[1:].reshape(4,4).tolist());mats[i]=m
        o=bpy.data.objects['CAM_POV_A' if i<200 else 'CAM_POV_B']
        o.rotation_mode='QUATERNION';o.rotation_quaternion=m.to_quaternion();o.location=m.translation
        for prop in ('location','rotation_quaternion'):o.keyframe_insert(prop,frame=i+1)
    return mats
def stage(s,player=None):
    mats=transform(s)
    s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=-.14
    # The swinging actor moves through these shafts. Both passes receive them in identical world positions.
    def wash(label,frame,offset,target,rgb,power,w,h):
        xyz=mats[frame]@Vector(offset);at=mats[frame]@Vector(target)
        lamp=bpy.data.lights.new(label,'AREA');lamp.energy=power;lamp.color=rgb
        lamp.shape='RECTANGLE';lamp.size=w;lamp.size_y=h;lamp.use_shadow=True
        o=bpy.data.objects.new(label,lamp);s.collection.children['POV_LIGHTS'].objects.link(o)
        o.location=xyz;o.rotation_euler=(at-xyz).to_track_quat('-Z','Y').to_euler()
    for f in (85,273):
        wash('Skylight | canopy edge',f,(-1.48,2.4,-2.34),(-.25,.14,-.45),(.29,.62,1.),96.,1.5,2.9)
        wash('Reflector | pool',f,(.46,-1.45,-1.9),(0,.07,-.65),(.16,.62,.71),22.,2.68,1.38)
        wash('Wet rock | grazing key',f,(1.2,1.65,.12),(-.24,.1,-.5),(.85,.89,1.),31.,1.82,1.0)
    wash('Wet bark | reflected fill',267,(.59,-.32,-.15),(-.23,.02,-.61),(.43,.71,.79),6.25,1.31,.81)
    if player:
        vm.apply_rig(s,player)
        # Insert A opens before the actor swings into the shafts placed at f85: the arm and cable were black.
        # Same cool canopy light, handed over to those shafts by f85.
        for label,offset,target,rgb,power,w,h in [
            ('Canopy gap | opening arm',(-1.05,1.05,-.30),(-.36,.16,-.80),(.42,.70,1.),36.,.9,1.3),
            ('Pool | opening underside',(.10,-.75,-.55),(-.34,.05,-.80),(.20,.62,.72),9.,1.1,.8)]:
            wash(label,72,offset,target,rgb,power,w,h)
            o=bpy.data.objects[label]
            for i in range(72,100):
                m=mats[i];xyz=m@Vector(offset);at=m@Vector(target)
                o.location=xyz;o.rotation_euler=(at-xyz).to_track_quat('-Z','Y').to_euler()
                o.keyframe_insert('location',frame=i+1);o.keyframe_insert('rotation_euler',frame=i+1)
                k=min(1.,max(0.,(85-i)/13.));o.data.energy=power*k*k;o.data.keyframe_insert('energy',frame=i+1)
            o.data.energy=0.;o.data.keyframe_insert('energy',frame=261)
        # Flash falloff and colour carry onto the user's fingers and the near canopy.
        for lamp in player.all_objects:
            if lamp.type=='LIGHT' and lamp.name.startswith('Pulse /'):
                lamp.data.color=(.78,.04,.225) if 'muzzle' in lamp.name else (.68,.044,.2)
    # Decaying magenta scatter and transient amber light at the gun-facing edge of the hull.
    for title,clr,radius in [('Leaves | flash return',(1.,.05,.32),.18),('Corsair | lantern return',(1.,.39,.105),.65)]:
        lamp=bpy.data.lights.new(title,'POINT');lamp.color=clr;lamp.shadow_soft_size=radius
        ob=bpy.data.objects.new(title,lamp);s.collection.children['POV_LIGHTS'].objects.link(ob)
        for i in vm.indices:
            m,q,grip,hand=vm.pose(i)
            if title.startswith('Leaves'):
                ob.location=mats[i]@Vector(m-q[:,2]*.12)
                lamp.energy=(1.20,.45,.16,.06,.095)[i%5] if i<275 else 0.
            else:
                ob.location=mats[275]@Vector((1.30,.85,-2.20))
                lamp.energy=(22.+13*math.sin(.16*i)) if i>=260 else 0.
            ob.keyframe_insert('location',frame=i+1);lamp.keyframe_insert('energy',frame=i+1)
    for tag in ('A','B'):
        cam=bpy.data.objects['CAM_POV_'+tag].data
        # Common circle of confusion across layers, including all surface and leaf droplets.
        cam.dof.use_dof=True;cam.dof.focus_distance=.91;cam.dof.aperture_fstop=23.0
    print('COMMON EXPOSURE',s.view_settings.exposure,s.view_settings.look,flush=True)

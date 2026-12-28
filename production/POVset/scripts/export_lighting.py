"""blender -t 3 -b POV.blend -P export_lighting.py  -> lighting.csv (one row per source frame).
Directions are unit vectors pointing FROM the gun TOWARD the light. *_cam axes = Blender camera: +x right, +y up, -z forward.
Moon visibility = share of 13 rays (6 cm disc) from the gun probe that reach the moon through the real, wind-animated canopy + near leaves."""
import bpy,csv,math,os,numpy as np
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
s=bpy.context.scene;ROOT=os.path.dirname(bpy.data.filepath)
for v in s.view_layers:
    for l in v.layer_collection.children:l.exclude=l.name=='POV_SOURCE_ASSETS'
moon=bpy.data.objects['POV_Moon_Key'];toM=(moon.matrix_world.to_3x3()@Vector((0,0,1))).normalized();blooms=[o for o in bpy.data.objects if o.type=='LIGHT' and o.name.startswith('POV_Bloom')];areas=[o for o in bpy.data.objects if o.type=='LIGHT' and o.data.type=='AREA']
skip=('POV_Sky','POV_Mist','POV_BloomHalo','SRC_Water','SRC_Mote','POV_Fall','POV_Pool','SRC_Spore','POV_CliffD','POV_CanopyRain','NEAR_RoofShadowCaster')
W=36/28;R=[]
def probe(cam):   # weapon volume: 0.60 m ahead, through pixel (1190,730)
    return cam.matrix_world@Vector(((1190-960)/1920*W*.60,-(730-540)/1920*W*.60,-.60))
rays=[(0,0)]+[(r*math.cos(a),r*math.sin(a)) for r in(.03,.06) for a in np.linspace(0,2*math.pi,6,endpoint=False)]
ax=toM.orthogonal().normalized();ay=toM.cross(ax)
for sh,f0 in(('A',72),('B',260)):
    cam=bpy.data.objects['CAM_POV_'+sh]
    for i in range(f0,f0+28):
        s.frame_set(i+1);dg=bpy.context.evaluated_depsgraph_get();p=probe(cam);vis=0;block=[False]*len(rays);O=[p+ax*a+ay*b for a,b in rays]
        for it in dg.object_instances:      # bounding-sphere cull, then exact ray test in object space
            o=it.object
            if o.type!='MESH' or o.name.startswith(skip) or not len(o.data.polygons):continue
            mw=it.matrix_world;bb=[Vector(c) for c in o.bound_box];c=mw@((bb[0]+bb[6])/2);rad=(bb[6]-bb[0]).length/2*max(mw.to_scale());d=c-p;t=d.dot(toM)
            if t<-rad or (d-toM*t).length>rad+.07:continue
            inv=mw.inverted();di=(inv.to_3x3()@toM)
            for k,q in enumerate(O):
                if not block[k] and o.ray_cast(inv@(q+toM*.02),di)[0]:block[k]=True
        vis=1-sum(block)/len(rays);q=cam.matrix_world.to_quaternion();C=cam.matrix_world.to_3x3().transposed()
        E=[]
        for l in blooms+areas:
            d=l.matrix_world.translation-p;r2=max(d.length_squared,.02);e=l.data.energy/(4*math.pi*r2) if l.data.type=='POINT' else l.data.energy/(math.pi*r2)*max(0,(-d.normalized()).dot((l.matrix_world.to_3x3()@Vector((0,0,-1))).normalized()))
            E.append((e,l.name,d,l.data.color))
        E.sort(key=lambda t:-t[0]);row=dict(i=i,blender_frame=i+1,shot=sh,cam_x=cam.matrix_world.translation.x,cam_y=cam.matrix_world.translation.y,cam_z=cam.matrix_world.translation.z,qw=q.w,qx=q.x,qy=q.y,qz=q.z,lens_mm=28,gun_x=p.x,gun_y=p.y,gun_z=p.z)
        m=C@toM;row.update(moon_visibility_raw=vis,moon_world_x=toM.x,moon_world_y=toM.y,moon_world_z=toM.z,moon_cam_x=m.x,moon_cam_y=m.y,moon_cam_z=m.z,moon_strength=moon.data.energy)
        for k,(e,n,d,c_) in enumerate(E[:3],1):
            u=C@d.normalized();row.update({'local%d_name'%k:n,'local%d_dist_m'%k:d.length,'local%d_irr'%k:e,'local%d_cam_x'%k:u.x,'local%d_cam_y'%k:u.y,'local%d_cam_z'%k:u.z,'local%d_r'%k:c_[0],'local%d_g'%k:c_[1],'local%d_b'%k:c_[2]})
        R.append(row)
v=np.array([r['moon_visibility_raw'] for r in R]);k=np.array([.25,.5,.25])
for a in(0,28):
    x=np.convolve(np.pad(v[a:a+28],1,'edge'),k,'valid')
    for j in range(28):R[a+j]['moon_visibility']=x[j]
order=list(R[0]);order.insert(order.index('moon_visibility_raw'),order.pop(order.index('moon_visibility')))
with open(os.path.join(ROOT,'lighting.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,order);w.writeheader()
    for r in R:w.writerow({k:(round(x,5) if isinstance(x,float) else x) for k,x in r.items()})
for sh in 'AB':print('MOON',sh,' '.join('%.1f'%r['moon_visibility'] for r in R if r['shot']==sh));print('LOCAL',sh,[ (r['i'],r['local1_name'],round(r['local1_irr'],2)) for r in R if r['shot']==sh][::5])

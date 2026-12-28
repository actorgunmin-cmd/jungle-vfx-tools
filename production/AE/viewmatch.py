"""Both first-person shots use one head transform and one socket transform per source time."""
import numpy as np, math
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent
indices=list(range(72,100))+list(range(260,288))
lens=1920*28/36
source=np.loadtxt(D/'events.csv',delimiter=',',skiprows=1)
def interp(i,knots):return np.interp(i,*zip(*knots))
def point(x,y,d):return np.array([(x-960)*d/lens,(540-y)*d/lens,-d])
def proj(p):return np.array([960+lens*p[0]/-p[2],540-lens*p[1]/-p[2]])
def unit(v):return v/np.linalg.norm(v)
def axes(z,angle):
    z=unit(np.array(z));x=unit(np.cross([0.,1.,0.],z));y=np.cross(z,x)
    a=math.radians(angle)
    return np.stack([x*math.cos(a)+y*math.sin(a),y*math.cos(a)-x*math.sin(a),z],axis=1)
def head(i):
    if i<200:
        return interp(i,[(72,-.5),(77,-1.4),(84,-2.65),(91,-3.6),(99,-5.2)]),interp(i,[(72,.8),(86,-2.1),(99,-1.7)]),-.8
    return (interp(i,[(260,.9),(264,.05),(268,-1.5),(271,-2.9),(274,-5.2),(278,-10.6),(282,-13.6),(287,-15.9)]),
        interp(i,[(260,2.8),(267,1.65),(272,-1.7),(278,-5.4),(287,-7.8)]),
        interp(i,[(260,-3.5),(267,-3.),(275,1.3),(280,2.7),(287,1.3)]))
def pose(i):
    pitch,yaw,roll=head(i);recoil=[.61,1.,.39,.07,-.041][i%5] if i<275 else 0
    if i<200:
        # The rope is held above the actor's head. Aim first sweeps across the lower field of view.
        x=interp(i,[(72,998),(77,1042),(81,1084),(86,1128),(90,1101),(96,1142),(99,1160)])
        y=interp(i,[(72,634),(76,619),(80,697),(84,725),(88,714),(93,721),(97,684),(99,643)])
        gx,gy,rollgun=236+1.85*(i-72),263+pitch*10,-7.4
    else:
        # The actor lowers the gun rapidly out of sight from f273. Keep the same arm and elbow arc.
        x=interp(i,[(260,1180),(264,1149),(269,1093),(272,1041),(275,918),(278,789),(283,711),(287,767)])
        y=interp(i,[(260,574),(264,607),(269,663),(272,734),(274,869),(276,1115),(278,1480),(282,1694),(287,1752)])
        gx,gy,rollgun=266+yaw*8.,247+pitch*18.,-6.3+.92*(i-260)
    j=max(0,i-1)
    dx,dy=np.clip(source[i,1:3]-source[j,1:3],-66,66)*source[i,5]
    x+=.12*dx+6*recoil
    y+=.21*dy-29*recoil
    dist=1.058-.029*recoil-.00015*max(0,y-762)
    m=point(x,y,dist)
    aim=point(804+1.64*(x-1010),416+(y-606)*1.67-16.*recoil,dist+1.62)
    gun=axes(m-aim,rollgun+2.4*recoil+1.6*math.sin(i*.42))
    grip=point(gx+11*math.sin(.139*i)+1.7*recoil,gy+12*math.cos(.164*i),.501+.019*math.cos(.112*i))
    palm=axes([.035,.014,1.],-7+roll-3.2*math.sin(.18*i))
    return m,gun,grip,palm
import sys
sys.path.insert(0,str(R/'Continuity'))
from viewmatch_corrected import head,pose,fires
def export(name='socket.csv'):
    out=[]
    for i in indices:
        m,q,g,w=pose(i);d=-q[:,2]
        out.append([i,*proj(m),*proj(m+d*1.65),*m,*d,.042*lens/-m[2],int(i%5==0 and i<275)])
    np.savetxt(D/name,out,delimiter=',',fmt='%.8f',header='i,x,y,aim_x,aim_y,cx,cy,cz,dx,dy,dz,diameter_px,fire',comments='')
def cameras(s,save=False):
    import bpy
    from mathutils import Euler
    result=[]
    for tag,start in [('A',72),('B',260)]:
        o=bpy.data.objects['CAM_POV_'+tag]
        samples=[]
        for i in range(start-1,start+29):
            s.frame_set(i+1);rot=o.matrix_world.to_quaternion()
            angles=head(i)
            samples.append((i,rot@Euler([math.radians(a) for a in angles],'XYZ').to_quaternion()))
        for i,q in samples:
            o.rotation_quaternion=q;o.keyframe_insert('rotation_quaternion',frame=i+1)
        for i in range(start,start+28):
            s.frame_set(i+1)
            result.append([i,*np.array(o.matrix_world).ravel()])
    if save:
        export()
        np.savetxt(D/'head.csv',result,delimiter=',',fmt='%.10f')
def apply_rig(s,collection):
    from mathutils import Matrix
    import bpy
    gun=next(o for o in collection.objects if o.name.startswith('01   /'))
    hold=next(o for o in collection.objects if o.name.startswith('02   /'))
    for i in indices:
        m,q,g,w=pose(i)
        for ob,xyz,r in [(gun,m,q),(hold,g,w)]:
            ob.location=xyz;ob.rotation_quaternion=Matrix(r.tolist()).to_quaternion()
            ob.keyframe_insert('location',frame=i+1);ob.keyframe_insert('rotation_quaternion',frame=i+1)
    for lamp in collection.all_objects:
        if lamp.type!='LIGHT':continue
        if lamp.name.startswith('Heart bounce'):lamp.data.animation_data_clear();lamp.data.energy=0
        if lamp.name.startswith('Pulse /'):
            for i in [274,275,287]:
                lamp.data.energy=0;lamp.data.keyframe_insert('energy',frame=i+1)
if __name__=='__main__':
    import bpy
    cameras(bpy.context.scene,True)


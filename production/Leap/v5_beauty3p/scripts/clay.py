import bpy,os
from mathutils import Vector
S=bpy.context.scene
def m(n,c,r=.6):
    M=bpy.data.materials.new('C_'+n); M.use_nodes=True; b=next(x for x in M.node_tree.nodes if x.type=='BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value=(*c,1); b.inputs['Roughness'].default_value=r; return M
def apply():
    for o in S.objects:
        if o.type=='LIGHT': o.hide_render=True
    sk,gl,ey,to=m('skin',(.16,.50,.42)),m('gill',(.30,.62,.50)),m('eye',(.004,.006,.008),.15),m('tongue',(.6,.12,.14)); mo=m('mouth',(.03,.05,.05))
    for o in S.objects:
        if o.type!='MESH' or o.is_holdout: continue
        n=o.name; q=ey if 'Eye_' in n else to if 'Tongue' in n else gl if('Gill' in n or 'Fin' in n) else sk if('Skin' in n or 'Eyelid' in n) else None
        if q:
            for s in o.material_slots:
                if s.material: s.material=q
    for n in S.world.node_tree.nodes:
        if n.type=='BACKGROUND': n.inputs[0].default_value=(.45,.6,.7,1); n.inputs[1].default_value=.16
    for loc,e in(((-3,-4,5),190),((4,-2,1),55)):
        L=bpy.data.lights.new('K','AREA'); L.energy=e; L.size=2.; o=bpy.data.objects.new('K',L); S.collection.objects.link(o); o.parent=S.objects['CTRL_Lights']; o.location=loc; o.rotation_mode='QUATERNION'; o.rotation_quaternion=(Vector((.6,0,0))-Vector(loc)).to_track_quat('-Z','Y'); o.visible_camera=False

"""Shared night-canopy look for the axolotl: one material + light rig for the grip tile, Flight, Leap and Return scenes.
    import relight; relight.apply('leap'|'grip'|'return'|'flight')     nothing is saved, call before rendering
World: +X screen right, +Y away from the lens, +Z up, 1 BU = 100 plate px at scale 1. The falls stand behind, screen right.
"""
import bpy,math,csv,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
R=Path(__file__).resolve().parents[3]; FOC,DIST=3744.8519,37.448519; VERSION='N3'
P=dict(belly=1.0,tip=1.5,ao_d=.42,sss=.55,sss_s=.052,fall=165.,edge=80.,key=200.,strip=13.,fill=11.,eye=20.,catch=260.,pink=55.,world=.10)
C0=Vector((.62,0.,-.05))                                      # body centre inside the light rig's space
def events():
    rows=[list(map(float,l.split(','))) for l in (R/'AE/events.csv').read_text(encoding='utf-8-sig').splitlines()[1:] if l.strip()]
    return {int(r[0]):r for r in rows}
def col(n,name): return next(i for i in n.inputs if i.name==name and i.enabled)
class G:
    def __init__(s,m): s.m=m; s.t=m.node_tree; s.L=s.t.links.new
    def new(s,k,**kw):
        n=s.t.nodes.new(k); [setattr(n,a,b) for a,b in kw.items()]; return n
    def feed(s,i,v):
        if isinstance(v,(int,float)): i.default_value=v
        elif isinstance(v,tuple): i.default_value=(*v,1.)[:4]
        else: s.L(v,i)
    def math(s,op,a,b=0.,c=None):
        n=s.new('ShaderNodeMath',operation=op); s.feed(n.inputs[0],a); s.feed(n.inputs[1],b)
        if c is not None: s.feed(n.inputs[2],c)
        return n.outputs[0]
    def mul(s,a,b): return s.math('MULTIPLY',a,b)
    def add(s,a,b): return s.math('ADD',a,b)
    def ramp(s,x,a,b,lo=0.,hi=1.):
        n=s.new('ShaderNodeMapRange',interpolation_type='SMOOTHSTEP'); s.feed(n.inputs[0],x)
        for k,v in zip((1,2,3,4),(a,b,lo,hi)): n.inputs[k].default_value=v
        return n.outputs[0]
    def mix(s,f,a,b,mode='MIX'):
        n=s.new('ShaderNodeMixRGB',blend_type=mode); s.feed(n.inputs[0],f); s.feed(n.inputs[1],a); s.feed(n.inputs[2],b); return n.outputs[0]
    def attr(s,name): return s.new('ShaderNodeAttribute',attribute_name=name)
    def ao(s,d,samples=8):
        n=s.new('ShaderNodeAmbientOcclusion',samples=samples); n.inputs['Distance'].default_value=d; return n.outputs['AO']
def src(i): return i.links[0].from_socket if i.is_linked else (tuple(i.default_value) if hasattr(i.default_value,'__len__') else float(i.default_value))
def skin(m):
    g=G(m); b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); glow=g.attr('glow').outputs['Factor']; mouth=g.attr('mouth').outputs['Factor']; dry=g.math('SUBTRACT',1.,mouth)
    wide=g.ramp(g.ao(P['ao_d']),.18,.92); tight=g.ramp(g.ao(.11),.12,.85); occ=g.mul(g.add(g.mul(wide,.62),.38),g.add(g.mul(tight,.55),.45))
    bel=g.ramp(glow,.18,.95); base=src(b.inputs['Base Color'])
    # counter-shading: deep lagoon back, paler belly
    tint=g.mix(bel,(.62,.84,.84),(1.,1.,.97)); tint=g.mix(mouth,tint,(1,1,1)); c=g.mix(1.,base,tint,'MULTIPLY'); g.feed(b.inputs['Base Color'],g.mix(1.,c,g.mix(occ,(.12,.20,.26),(1,1,1)),'MULTIPLY'))
    # light leaking out from inside the belly: strongest where the wall faces us and is thin, dies toward the silhouette
    lw=g.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value=.5; core=g.math('POWER',g.math('SUBTRACT',1.,lw.outputs['Facing']),1.7)
    e=g.mul(g.mul(g.math('POWER',bel,1.7),core),g.mul(occ,dry)); no=g.new('ShaderNodeTexNoise'); g.L(g.attr('rest').outputs['Vector'],no.inputs['Vector']); no.inputs['Scale'].default_value=5.; e=g.mul(e,g.ramp(no.outputs[0],.25,.75,.62,1.12))
    g.feed(b.inputs['Emission Color'],g.mix(e,(.05,.62,.36),(.36,1.,.68))); g.feed(b.inputs['Emission Strength'],g.add(g.mul(e,P['belly']),g.mul(mouth,.018)))
    g.feed(b.inputs['Subsurface Weight'],g.mul(dry,P['sss'])); b.inputs['Subsurface Scale'].default_value=P['sss_s']; b.inputs['Subsurface Radius'].default_value=(.30,1.,.70)
    g.feed(b.inputs['Roughness'],g.add(g.mul(src(b.inputs['Roughness']),.7),.16)); g.feed(b.inputs['Coat Weight'],g.mul(dry,.9)); b.inputs['Coat Roughness'].default_value=.055; b.inputs['Coat IOR'].default_value=1.36
def film(m,kind):
    g=G(m); b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); t=next(n for n in m.node_tree.nodes if n.type=='BSDF_TRANSLUCENT'); a=g.attr('tip' if kind=='gill' else 'edge').outputs['Factor']; base=src(b.inputs['Base Color'])
    occ=g.add(g.mul(g.ramp(g.ao(.20),.1,.9),.65),.35); dark=(.40,.66,.64) if kind=='gill' else (.42,.68,.70)
    c=g.mix(1.,base,g.mix(a,dark,(.85,1.,.96)),'MULTIPLY'); g.feed(b.inputs['Base Color'],g.mix(1.,c,g.mix(occ,(.2,.25,.32),(1,1,1)),'MULTIPLY')); g.feed(t.inputs['Color'],g.mix(.35,base,(.42,.92,.90)))
    g.feed(b.inputs['Emission Color'],(.42,1.,.74)); g.feed(b.inputs['Emission Strength'],g.mul(g.math('POWER',a,2.6),P['tip'] if kind=='gill' else .10)); b.inputs['Coat Roughness'].default_value=.06
    for n in m.node_tree.nodes:                                 # more of the membrane is lit from behind
        if n.type=='MIX_SHADER' and any(l.from_node.type=='BSDF_TRANSLUCENT' for i in n.inputs for l in i.links) and not n.inputs[0].is_linked: n.inputs[0].default_value=.62
def lid_line(m):
    # closed lid: the crease must stay a crisp dark line, so scatter, coat and glow are switched off along it
    g=G(m); b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    k=[n for n in m.node_tree.nodes if n.type=='MIX_RGB' and n.inputs[0].is_linked and not n.inputs[2].is_linked and n.inputs[2].default_value[0]<.002]
    if not k: return
    a=g.math('MINIMUM',g.mul(src(k[0].inputs[0]),1.15),1.); inv=g.math('SUBTRACT',1.,a)
    g.feed(b.inputs['Base Color'],g.mix(a,src(b.inputs['Base Color']),(.0008,.006,.008)))
    for n in('Subsurface Weight','Coat Weight','Emission Strength'): g.feed(b.inputs[n],g.mul(src(b.inputs[n]),inv))
def eyeball(m):
    # near-black wet eye: no self light, deep iris, tight coat for the catchlight
    g=G(m); b=next((n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
    if not b: return
    g.feed(b.inputs['Base Color'],g.mix(1.,src(b.inputs['Base Color']),(.22,.26,.26),'MULTIPLY'))
    for l in list(b.inputs['Emission Strength'].links): m.node_tree.links.remove(l)
    b.inputs['Emission Strength'].default_value=0.; b.inputs['Subsurface Weight'].default_value=0. if not b.inputs['Subsurface Weight'].is_linked else 0.
    if not b.inputs['Coat Weight'].is_linked: b.inputs['Coat Weight'].default_value=1.
    if not b.inputs['Coat Roughness'].is_linked: b.inputs['Coat Roughness'].default_value=.04
def small(m):
    for n in m.node_tree.nodes:
        if n.type=='BSDF_PRINCIPLED':
            i=n.inputs['Emission Strength']
            if not i.is_linked: i.default_value*=.30
def materials(prefix_objs):
    done=set()
    for o in prefix_objs:
        for s in o.material_slots:
            m=s.material
            if not m or m.name in done: continue
            done.add(m.name); k=o.name
            if 'Skin' in k: skin(m)
            elif 'Eyelid' in k: skin(m); lid_line(m)
            elif 'Eye_' in k: eyeball(m)
            elif 'Gill' in k: film(m,'gill')
            elif 'Tail_Fin' in k: film(m,'fin')
            else: small(m)
    return sorted(done)
def lamp(name,E,color,loc,size,par,target=C0,sy=None):
    L=bpy.data.lights.new('N_'+name,'AREA'); L.energy=E; L.color=color; L.size=size
    if sy: L.shape='RECTANGLE'; L.size_y=sy
    o=bpy.data.objects.new('N_'+name,L); bpy.context.scene.collection.objects.link(o); o.parent=par; o.location=loc; o.rotation_mode='QUATERNION'; o.rotation_quaternion=(target-Vector(loc)).to_track_quat('-Z','Y'); o.visible_camera=False; return o
def screen(kind,i):
    """creature centre on the plate + scale at source frame i"""
    if kind=='grip':
        k=np.loadtxt(R/'CableLock/lock.csv',delimiter=',',skiprows=1); c=np.load(R/'CableLock/center.npy')[i]; y=k[i,-1]; return float(np.interp(y,np.arange(1080),c[0])),float(y),1.
    return None
def apply(kind,**over):
    P.update(over); S=bpy.context.scene; f0,f1=dict(leap=(207,243),grip=(137,200),flight=(199,208)).get(kind,(287,325)); grip=kind in('grip','flight')
    for o in list(S.objects):
        if o.type=='LIGHT': o.hide_render=True; o.animation_data_clear()
    names=[o for o in S.objects if o.type=='MESH' and o.material_slots and not o.is_holdout and (o.name.startswith(('F_','Flight_Skin')) or o.name in('Axolotl_Skin','Gill_Filaments','Tail_Fin','Eye_L','Eye_R','Eyelid_L','Eyelid_R','Tongue'))]
    m=materials(names)
    for n in S.world.node_tree.nodes:
        if n.type=='BACKGROUND': n.inputs[0].default_value=(.07,.20,.34,1); n.inputs[1].default_value=P['world']
    par=S.objects.get('CTRL_Lights')
    lamp('Falls',P['fall'],(.07,.62,.56),(4.3,4.4,2.3),2.6,par,sy=4.4)                     # cold sheet of light from the waterfall
    lamp('Falls_edge',P['edge'],(.10,.72,.58),(-3.3,4.0,2.9),1.8,par,sy=3.)                # its scatter round the far side
    lamp('Canopy',P['key'],(.48,.92,.84),(-2.5,-2.4,5.0),1.0,par)                         # moon gap: high, so chin, armpits and tail base fall off
    lamp('Wet_strip',P['strip'],(.50,1.,.88),(2.3,-2.5,3.6),.10,par,sy=1.9)              # narrow highlight on wet skin
    lamp('Fill',P['fill'],(.35,.65,.80),(1.8,-6.,.3),2.4,par)
    lamp('Eye',P['eye'],(.95,1.,1.),(.2,-6.,3.6),.30,par)
    ca=lamp('Catch',P['catch'],(.92,1.,1.),(-1.5,-6.,2.9),.85,par)                        # catchlight, linked to the eyeballs only
    co=bpy.data.collections.new('N_eyes'); [co.objects.link(o) for o in names if 'Eye_' in o.name]; ca.light_linking.receiver_collection=co
    for o in S.objects:
        if o.name.startswith(('N_Falls','N_Wet')): o.data.specular_factor=.40
    # hearts leaving the muzzle: positioned from the tracked muzzle at the creature's own depth, low screen left
    E=events(); pk=lamp('Muzzle',1.,(1.,.16,.46),(-3,-1.,-3),.8,None); cam=S.camera
    for i in range(f0,f1+1):
        S.frame_set(i+1); c=(par.matrix_world@C0) if par else C0; ev=E.get(i,[i,-200,650,0,0,0,0,0,0]); d=c.y+DIST
        if kind=='grip': x,y,s=screen(kind,i); off=Vector(((ev[1]-x)/100,0,-(ev[2]-y)/100))
        else: x=960+FOC*c.x/d; y=540-FOC*c.z/d; k=d/FOC; off=Vector(((ev[1]-x)*k,0,-(ev[2]-y)*k))
        off.z=min(off.z,-1.5); l=off.length; off*=max(1.9,min(l,4.2))/l; off.y=-1.1; w=c+off
        sh=E.get(i,[0]*9)[8]; pv=E.get(i-1,[0]*9)[8]; live=0. if kind=='return' and i>330 else .055; p=P['pink']*(max(sh,.30*pv)+live)
        pk.location=w; pk.rotation_quaternion=(c-w).to_track_quat('-Z','Y'); pk.data.energy=p
        pk.keyframe_insert('location',frame=i+1); pk.keyframe_insert('rotation_quaternion',frame=i+1); pk.data.keyframe_insert('energy',frame=i+1)
    for a in (pk.animation_data.action,pk.data.animation_data.action):
        for la in a.layers:
            for st in la.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves:
                        for q in fc.keyframe_points: q.interpolation='CONSTANT' if fc.data_path=='energy' else 'LINEAR'
    # the plate lens: focus holds on the actor and rifle, so the final rush toward the lens softens optically
    cd=cam.data
    if cd.lens<100: cd.dof.use_dof=True; cd.dof.focus_object=None; cd.dof.focus_distance=DIST; cd.dof.aperture_fstop=cd.lens*1e-3/.033; cd.dof.aperture_blades=7
    S['relight']=VERSION; print('RELIGHT',VERSION,kind,m,flush=True)

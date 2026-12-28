"""Film look for the axolotl: wet translucent amphibian skin, amber key from screen upper left matched to the actor, teal forest fill and rim, bioluminescent freckles.
import cinema; cinema.apply()   -> replaces relight.apply, nothing is saved"""
import bpy,sys,os,math,numpy as np; from mathutils import Vector
sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'scripts')); import relight as RL; from relight import G,src,lamp
VERSION='C7'
P=dict(key=540.,rake=700.,fall=130.,edge=40.,fill=34.,top=42.,eye=14.,catch=190.,pink=20.,world=.095,belly=.34,bio=1.0,tip=.55,sss=.085,bump=1.,inner=0.,rays=230.)
AMBER=(1.,.50,.24); TEAL=(.07,.52,.60)     # AmberKey / moon hues of AE/bgq/lights.csv, forest teal kept in the rim
def skin(m,lid=False):
    g=G(m); T=m.node_tree; b=next(n for n in T.nodes if n.type=='BSDF_PRINCIPLED'); rest=g.attr('rest').outputs['Vector']; glow=g.attr('glow').outputs['Factor']; mouth=g.attr('mouth').outputs['Factor']; thin=g.attr('thin').outputs['Factor']; dry=g.math('SUBTRACT',1.,mouth); old=src(b.inputs['Base Color'])
    def noise(sc,det=4.,ro=.55,dist=0.):
        n=g.new('ShaderNodeTexNoise'); g.L(rest,n.inputs['Vector']); n.inputs['Scale'].default_value=sc; n.inputs['Detail'].default_value=det; n.inputs['Roughness'].default_value=ro; n.inputs['Distortion'].default_value=dist; return n.outputs[0]
    warp=g.new('ShaderNodeTexNoise'); g.L(rest,warp.inputs['Vector']); warp.inputs['Scale'].default_value=7.; mv=g.new('ShaderNodeMixRGB',blend_type='LINEAR_LIGHT'); mv.inputs[0].default_value=.045; g.L(rest,mv.inputs[1]); g.L(warp.outputs[1],mv.inputs[2]); wv=mv.outputs[0]
    def voro(sc,feat='F1',rnd=1.):
        n=g.new('ShaderNodeTexVoronoi',feature=feat); g.L(wv,n.inputs['Vector']); n.inputs['Scale'].default_value=sc; n.inputs['Randomness'].default_value=rnd; return n
    bel=g.ramp(glow,.16,.92); wide=g.ramp(g.ao(.42),.18,.92); tight=g.ramp(g.ao(.10,6),.12,.85); occ=g.mul(g.add(g.mul(wide,.5),.5),g.add(g.mul(tight,.55),.45))
    # pigment: slate-teal back, lagoon flanks, pale belly; blotches with soft broken borders, chromatophore pepper
    big=noise(3.1,5.,.62,.6); mid=noise(9.5,5.,.6); fine=noise(48.,3.,.6)
    c=g.mix(g.ramp(big,.36,.64),(.050,.250,.290),(.150,.560,.490)); c=g.mix(g.ramp(mid,.54,.62),c,(.014,.085,.120)); c=g.mix(g.mul(g.ramp(mid,.30,.40,1.,0.),.55),c,(.300,.740,.600))
    pv=voro(34.); pep=g.ramp(pv.outputs['Distance'],.16,.30,1.,0.); c=g.mix(g.mul(pep,g.ramp(noise(13.),.42,.60)),c,(.010,.045,.065)); gold=g.ramp(voro(61.).outputs['Distance'],.10,.17,1.,0.); c=g.mix(g.mul(gold,.55),c,(.42,.40,.16))
    c=g.mix(bel,c,g.mix(g.ramp(fine,.35,.65),*(((.58,.80,.70),(.72,.88,.76)) if P['inner']==0 else ((.25,.52,.41),(.33,.60,.48)))))
    # blood under thin skin: fingers, toes, gill roots, cheeks
    c=g.mix(g.mul(g.ramp(thin,.25,1.),.42),c,(.50,.17,.17)); c=g.mix(1.,c,g.mix(occ,(.20,.26,.32),(1,1,1)),'MULTIPLY'); g.feed(b.inputs['Base Color'],g.mix(mouth,c,old))
    g.feed(b.inputs['Subsurface Weight'],g.mul(dry,.92)); b.inputs['Subsurface Scale'].default_value=P['sss']; b.inputs['Subsurface Radius'].default_value=(1.,.72,.52)
    # relief: fine wrinkle net, granules, slack folds; water film pools in it
    net=voro(23.,'DISTANCE_TO_EDGE').outputs['Distance']; gran=voro(58.).outputs['Distance']; h=g.add(g.mul(g.ramp(net,0.,.16),.62),g.add(g.mul(g.math('SUBTRACT',1.,gran),.42),g.add(g.mul(mid,.9),g.mul(noise(120.,2.),.16))))
    bp=g.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=1.*P['bump']; bp.inputs['Distance'].default_value=.017; g.L(h,bp.inputs['Height'])
    dv=voro(15.); bead=g.mul(g.ramp(dv.outputs['Distance'],.05,.21,1.,0.),g.ramp(dv.outputs['Color'],.60,.64)); film=g.ramp(noise(5.5,3.),.34,.62); b2=g.new('ShaderNodeBump'); b2.inputs['Strength'].default_value=.75; b2.inputs['Distance'].default_value=.017; g.L(g.add(g.mul(bead,1.),g.mul(h,.22)),b2.inputs['Height'])
    g.L(bp.outputs[0],b.inputs['Normal']); g.L(b2.outputs[0],b.inputs['Coat Normal'])
    g.feed(b.inputs['Roughness'],g.add(.30,g.mul(fine,.26))); b.inputs['IOR'].default_value=1.38; g.feed(b.inputs['Coat Weight'],g.mul(dry,g.math('MAXIMUM',g.add(.30,g.mul(film,.70)),bead))); g.feed(b.inputs['Coat Roughness'],g.add(.03,g.mul(g.math('SUBTRACT',1.,film),.16))); b.inputs['Coat IOR'].default_value=1.34
    # own light: freckles in uneven rows, dim belly lantern seen through flesh
    sv=voro(15.); dot=g.ramp(sv.outputs['Distance'],.03,.24,1.,0.); hal=g.ramp(sv.outputs['Distance'],.10,.42,1.,0.); on=g.ramp(sv.outputs['Color'],.50,.62); zone=g.mul(g.ramp(noise(2.3),.40,.56),g.math('SUBTRACT',1.,g.mul(bel,.8))); sp=g.mul(g.mul(g.add(dot,g.mul(g.mul(hal,hal),.13)),on),g.mul(zone,dry))
    lw=g.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value=.5; core=g.math('POWER',g.math('SUBTRACT',1.,lw.outputs['Facing']),1.6); lan=g.mul(g.mul(g.math('POWER',bel,1.6),core),g.mul(g.ramp(mid,.30,.70,.45,1.1),g.mul(occ,dry))); k_=0. if lid else 1.
    g.feed(b.inputs['Emission Strength'],g.add(g.add(g.mul(sp,P['bio']*k_),g.add(g.mul(lan,P['belly']),g.mul(g.mul(g.add(.45,g.mul(core,.75)),g.mul(g.ramp(mid,.30,.62,1.15,.55),g.mul(occ,dry))),P['inner']))),g.mul(mouth,.014))); g.feed(b.inputs['Emission Color'],g.mix(g.ramp(sp,.05,.5),(.10,.80,.52),(.16,1.,.80)))
def mood(t,G):
    """self light by feeling: slow breathing at rest, a two-frame flash that rings down at every startle, brighter while laughing"""
    k=[r for r in G.FACE]; T=[r[0] for r in k]; laugh=float(np.interp(t,T,[r[5] for r in k])); e=1+.30*math.sin(2*math.pi*t/34.)+.35*laugh; last=-99
    for r in k:
        if r[1]>=.6 and r[9]>=1.05 and r[0]-last>6: last=r[0]; u=t-r[0]; e+=1.7*(min(max((u+1.6)/2.,0),1) if u<.4 else math.exp(-(u-.4)/4.5))
    return e
SHAFTS=((179.5,3.2,.9),(219.5,3.0,1.0),(300.,3.0,.9))                     # moments in a moonbeam: centre, sigma, gain
def shaft(t): return sum(g*math.exp(-.5*((t-c)/w)**2) for c,w,g in SHAFTS)
def flicker(t): return 1+.055*math.sin(.83*t)+.035*math.sin(1.97*t+1.3)+.02*math.sin(3.1*t+.4)
def animate(m,f0,f1,G):
    T=m.node_tree; b=next(n for n in T.nodes if n.type=='BSDF_PRINCIPLED'); i=b.inputs['Emission Strength']
    if not i.is_linked: return
    g=globals()['G'](m); v=T.nodes.new('ShaderNodeValue'); v.name='MOOD'; o=i.links[0].from_socket; g.L(g.mul(o,v.outputs[0]),i)
    for t in range(f0-1,f1+2): v.outputs[0].default_value=mood(t,G); v.outputs[0].keyframe_insert('default_value',frame=t+1)
def gills(m,kind):
    RL.film(m,kind); b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); t=next(n for n in m.node_tree.nodes if n.type=='BSDF_TRANSLUCENT'); g=G(m); a=g.attr('tip' if kind=='gill' else 'edge').outputs['Factor']
    if kind=='gill': g.feed(b.inputs['Base Color'],g.mix(g.ramp(a,.05,.85),(.42,.12,.15),g.mix(.35,src(b.inputs['Base Color']),(.10,.42,.40)))); g.feed(t.inputs['Color'],g.mix(g.ramp(a,.1,.9),(.90,.32,.30),(.30,.78,.68)))
    if kind=='fin':                                             # a fin that grows out of the tail: opaque skin at the root, thin see-through membrane between soft rays at the rim
        al=g.attr('along').outputs['Factor']; rest=g.attr('rest').outputs['Vector']; n=g.new('ShaderNodeTexNoise'); g.L(rest,n.inputs['Vector']); n.inputs['Scale'].default_value=7.; n.inputs['Detail'].default_value=5.; n=n.outputs[0]
        ph=g.add(g.mul(al,P['rays']),g.add(g.mul(a,2.6),g.mul(n,2.2))); ray=g.ramp(g.math('SINE',ph),-.25,1.05); ray=g.mul(ray,g.ramp(a,.05,.30)); root=g.ramp(a,.10,.62,1.,0.); mott=g.ramp(n,.40,.62)
        col=g.mix(root,g.mix(ray,(.050,.22,.20),(.13,.36,.30)),g.mix(mott,(.030,.13,.15),(.13,.40,.35))); g.feed(b.inputs['Base Color'],col); g.feed(t.inputs['Color'],g.mix(ray,(.10,.38,.36),(.24,.54,.45)))
        g.feed(b.inputs['Emission Color'],(.12,.80,.56)); g.feed(b.inputs['Emission Strength'],g.mul(g.add(g.mul(ray,.05),g.mul(root,.06)),1.))
        op=g.math('MINIMUM',g.add(g.mul(root,.62),g.add(g.mul(ray,.26),g.add(.30,g.mul(g.ramp(a,.93,1.),.16)))),1.); mx=m.node_tree.nodes['Mix Shader.001']; g.feed(mx.inputs[0],op)
    b.inputs['Roughness'].default_value=.32 if not b.inputs['Roughness'].is_linked else 0
def apply(**over):
    P.update(over); RL.P.update(tip=P['tip']); S=bpy.context.scene; f0,f1=int(S.frame_start)-1,int(S.frame_end)
    for o in list(S.objects):
        if o.type=='LIGHT' and not o.name.startswith('POP'): o.hide_render=True; o.animation_data_clear()
    names=[o for o in S.objects if o.type=='MESH' and o.material_slots and not o.is_holdout and o.name.startswith(('F_','Flight_Skin'))]; done=set()
    for o in names:
        for s in o.material_slots:
            m=s.material
            if not m or m.name in done: continue
            done.add(m.name); k=o.name
            if 'Skin' in k: skin(m)
            elif 'Eyelid' in k: RL.skin(m); RL.lid_line(m)
            elif 'Eye_' in k: RL.eyeball(m)
            elif 'Gill' in k: gills(m,'gill')
            elif 'Tail_Fin' in k: gills(m,'fin')
            else: RL.small(m)
    for n in S.world.node_tree.nodes:
        if n.type=='BACKGROUND': n.inputs[0].default_value=(.06,.20,.30,1); n.inputs[1].default_value=P['world']
    for o in S.objects:                                         # crown: real gold that only reflects; the gems keep a trace of their own light
        if o.type=='MESH' and (o.parent and o.parent.name.startswith('CROWN')) or o.name.startswith(('Five-lobed','Hammered','Floating gold','Milgrain','Ocean glass','Heart cabochon')):
            for sl in getattr(o,'material_slots',[]):
                if not sl.material or not sl.material.use_nodes: continue
                gem=o.name.startswith(('Ocean','Heart'))
                for n in sl.material.node_tree.nodes:
                    if n.type=='BSDF_PRINCIPLED':
                        e=n.inputs['Emission Strength']
                        for l in list(e.links): sl.material.node_tree.links.remove(l)
                        e.default_value=.12 if gem else 0.
                        if not gem and not n.inputs['Roughness'].is_linked: n.inputs['Roughness'].default_value=.24
    import importlib; SH=importlib.import_module(os.environ.get('STAGE','stage'))
    for o in names:
        if any(q in o.name for q in('Skin','Gill','Tail_Fin')):
            for sl in o.material_slots:
                if sl.material and 'MOOD' not in sl.material.node_tree.nodes: animate(sl.material,f0,f1,SH)
    par=S.objects['CTRL_Lights']; W=RL.C0
    sun=lamp('Sun_amber',P['key'],AMBER,(-5.2,-3.4,4.0),2.6,par)                       # the actor's warm key: upper screen left, on the lens side
    lamp('Rake_amber',P['rake'],(1.,.40,.15),(-5.0,2.9,2.0),.5,par,sy=2.)          # its grazing part, the orange edge on sleeve and rope
    lamp('Falls',P['fall'],TEAL,(3.6,4.3,3.4),2.2,par,sy=4.); beam=lamp('Canopy',P['top'],(.30,.72,.92),(1.6,2.2,6.),1.6,par); lamp('Fill',P['fill'],(.12,.50,.56),(3.4,-5.4,-.6),3.2,par); lamp('Back_low',P['edge'],TEAL,(1.5,3.4,-3.4),2.,par)
    lamp('Eye',P['eye'],(.95,.86,.72),(-1.2,-6.,3.4),.30,par); ca=lamp('Catch',P['catch'],(1.,.84,.62),(-1.9,-6.,2.9),.8,par); co=bpy.data.collections.new('N_eyes'); [co.objects.link(o) for o in names if 'Eye_' in o.name]; ca.light_linking.receiver_collection=co
    # per-frame direction and strength solved from the actor's plate; elevation is held above the horizon, as directed (upper screen left)
    wk=np.genfromtxt(str(RL.R/'AE/bgq/warm_key.csv'),delimiter=',',names=True) if (RL.R/'AE/bgq/warm_key.csv').exists() else None
    if wk is not None:
        ff=np.arange(f0-1,f1+2); w=np.exp(-.5*(np.arange(-9,10)/3.)**2); w/=w.sum(); pick=lambda n:np.interp(ff,wk['frame'],np.convolve(np.pad(wk[n],9,'edge'),w,'valid')); sx,sy_,sz,st=[pick(n) for n in('world_smooth_x','world_smooth_y','world_smooth_z','rel_strength')]; st=np.clip(np.sqrt(st),.85,1.3)
        for k_,i in enumerate(ff):
            v=Vector((sx[k_],min(sy_[k_]-.18,-.30),.34+.30*sz[k_])).normalized()*7.4; sun.location=RL.C0+v; sun.rotation_quaternion=(-v).to_track_quat('-Z','Y'); sun.data.energy=P['key']*st[k_]*flicker(i)
            sun.keyframe_insert('location',frame=int(i)+1); sun.keyframe_insert('rotation_quaternion',frame=int(i)+1); sun.data.keyframe_insert('energy',frame=int(i)+1)
    E=RL.events(); pk=lamp('Muzzle',1.,(1.,.16,.46),(-3,-1.,-3),.6,None); FOC,DIST=RL.FOC,RL.DIST
    for i in range(f0,f1+1):
        S.frame_set(i+1); c=par.matrix_world@W; ev=E.get(i,[i,-200,650]+[0]*6); d=c.y+DIST; x=960+FOC*c.x/d; y=540-FOC*c.z/d; k=d/FOC; off=Vector(((ev[1]-x)*k,-.25,-(ev[2]-y)*k)); l=max(off.length,.9); pk.location=c+off; pk.rotation_quaternion=(c-pk.location).to_track_quat('-Z','Y'); pk.data.energy=P['pink']*max(ev[8],.34*E.get(i-1,[0]*9)[8],.08*E.get(i-2,[0]*9)[8])*(1. if l<9 else 0.)
        for n in('location','rotation_quaternion'): pk.keyframe_insert(n,frame=i+1)
        pk.data.keyframe_insert('energy',frame=i+1); beam.data.energy=P['top']*(1+6.*shaft(i)); beam.data.keyframe_insert('energy',frame=i+1)
    cd=S.camera.data; cd.dof.use_dof=True; cd.dof.focus_object=None; cd.dof.focus_distance=DIST; cd.dof.aperture_fstop=cd.lens*1e-3/.033; cd.dof.aperture_blades=7
    print('CINEMA',VERSION,sorted(done),flush=True)

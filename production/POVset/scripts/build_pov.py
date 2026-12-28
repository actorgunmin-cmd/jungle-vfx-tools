"""blender -b --factory-startup -P build_pov.py [-- base.blend]  -> POVset/POV.blend. Base is opened read-only and saved under a new name."""
import sys,os;sys.dont_write_bytecode=True
HERE=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.dirname(HERE);PRJ=os.path.dirname(ROOT);sys.path.insert(0,HERE)
import bpy
JS=os.path.join(PRJ,'Jungle','Jungle_Canopy_Set.blend');LIVE=os.path.join(PRJ,'AE','Canopy_Live2.blend')
BASE=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else (LIVE if os.path.exists(LIVE) else JS)
bpy.ops.wm.open_mainfile(filepath=BASE);print('BASE',BASE)
import jlib;from jlib import *
import time;T0=time.time();sc=bpy.context.scene;sc.frame_set(181)
W_,H_=36/28,36/28*9/16;rng=np.random.default_rng(77);jlib.rng=np.random.default_rng(78)
# ---------------------------------------------------------------- keep only assets + materials of the base
need=['AST_%s_%d'%(n,i) for n,k in(('HeroLeaf',6),('FernPlant',4),('PalmPlant',3),('BroadClump',5),('HangingMoss',5),('HangingRoots',4),('FoliageMass',5),('AlienBloom',3),('Spore',3)) for i in range(k)]+['AST_BloomHalo','SkyMist_Dome']
miss=[n for n in need if n not in bpy.data.meshes]
if miss:
    print('MISSING IN BASE, appended from Jungle set:',miss)
    with bpy.data.libraries.load(JS,link=False) as (a,b):b.meshes=[n for n in miss if n in a.meshes]
    import re
    for m in list(bpy.data.materials):     # appended duplicates -> upgraded base materials
        b_=re.sub(r'\.\d+$','',m.name)
        if b_!=m.name and b_ in bpy.data.materials:m.user_remap(bpy.data.materials[b_])
    for l in list(bpy.data.libraries):bpy.data.libraries.remove(l)
AST={n:bpy.data.meshes[n].copy() for n in need}
for n,m in AST.items():m.name='POV_'+n[4:] if n.startswith('AST_') else 'POV_Dome';m.use_fake_user=False
for m in AST.values():      # drop shape keys inherited from the live wind rig: this file has its own instanced wind
    if m.shape_keys:
        o=bpy.data.objects.new('tmp',m);sc.collection.objects.link(o);o.shape_key_clear()
for o in list(bpy.data.objects):bpy.data.objects.remove(o)
for c in list(bpy.data.collections):bpy.data.collections.remove(c)
for tmark in list(sc.timeline_markers):sc.timeline_markers.remove(tmark)
for v in list(sc.view_layers)[1:]:sc.view_layers.remove(v)
M=lambda n:bpy.data.materials[n]
def coll(n,p=None):c=bpy.data.collections.new(n);(p or sc.collection).children.link(c);return c
SET=coll('POV_SET');C_rock=coll('POV_01_Rock',SET);C_water=coll('POV_02_Water',SET);C_veg=coll('POV_03_Vegetation',SET);C_can=coll('POV_04_Canopy',SET);C_glow=coll('POV_05_AlienGlow',SET);C_air=coll('POV_06_Mist_Spores',SET)
NEAR=coll('POV_NEAR');NA=coll('NEAR_A_72_99',NEAR);NB=coll('NEAR_B_260_287',NEAR);C_l=coll('POV_LIGHTS');C_c=coll('POV_CAMERAS');SRC=coll('POV_SOURCE_ASSETS')
def obj(me,c,name=None,mw=None):
    o=bpy.data.objects.new(name or me.name,me);c.objects.link(o)
    if mw is not None:o.matrix_world=mw
    return o
# ---------------------------------------------------------------- fog: same look, re-keyed to the canyon and world locked
C0=(0.,-2.,.1)
def refog():
    g=bpy.data.node_groups.get('JUNGLE_FOG')
    if g is None:g=jlib.fog_group()
    g.nodes.clear();N=NT(g);gi=N.n('NodeGroupInput');go=N.n('NodeGroupOutput');ge=N.n('ShaderNodeNewGeometry')
    d=N.n('ShaderNodeVectorMath',{0:ge.outputs['Position'],1:C0},operation='SUBTRACT').outputs[0];ln=N.n('ShaderNodeVectorMath',{0:d},operation='LENGTH').outputs['Value'];d=N.n('ShaderNodeVectorMath',{0:d,'Scale':N.m('MINIMUM',N.m('DIVIDE',26.,ln),1.)},operation='SCALE').outputs[0];s=N.n('ShaderNodeSeparateXYZ',{0:d});y=N.m('MAXIMUM',s.outputs[1],.4)
    u=N.m('ADD',N.m('DIVIDE',N.m('DIVIDE',s.outputs[0],y),W_),.5);v=N.m('SUBTRACT',.5,N.m('DIVIDE',N.m('DIVIDE',s.outputs[2],y),H_))
    sq=lambda x,c,r:N.m('POWER',N.m('ABSOLUTE',N.m('DIVIDE',N.m('SUBTRACT',x,c),r)),2.)
    wis=N.rng(N.noise(N.n('ShaderNodeVectorMath',{0:d,1:(.13,.13,.24)},operation='MULTIPLY').outputs[0],1.7,5,.55,N.time(.011)),.3,.72,.5,1.45)
    c=N.n('ShaderNodeVectorMath',{0:(.0045,.0105,.0185),1:(0,0,0)},operation='ADD').outputs[0]
    for cu,cv,ru,rv,cc in[(.52,.02,.24,.27,(.075,.142,.215)),(.50,.52,.20,.26,(.022,.049,.080)),(.5,.80,.55,.16,(.007,.022,.042)),(.08,.25,.15,.30,(.015,.045,.082)),(.98,.22,.16,.30,(.018,.052,.090))]:
        k=N.n('ShaderNodeVectorMath',{0:cc,'Scale':N.m('EXPONENT',N.m('MULTIPLY',N.m('ADD',sq(u,cu,ru),sq(v,cv,rv)),-1.))},operation='SCALE').outputs[0];c=N.n('ShaderNodeVectorMath',{0:c,1:k},operation='ADD').outputs[0]
    c=N.n('ShaderNodeVectorMath',{0:c,'Scale':wis},operation='SCALE').outputs[0];dist=N.n('ShaderNodeCameraData').outputs['View Distance']
    k=N.m('MULTIPLY',N.m('MULTIPLY',N.m('MULTIPLY',N.m('MAXIMUM',N.m('SUBTRACT',dist,6.),0.),-.047),gi.outputs['Density']),wis)
    f=N.m('MULTIPLY',N.m('SUBTRACT',1.,N.m('EXPONENT',k)),N.n('ShaderNodeLightPath').outputs['Is Camera Ray'])
    em=N.n('ShaderNodeEmission',{0:c,1:1.});mx=N.n('ShaderNodeMixShader',{0:f,1:gi.outputs[0],2:em.outputs[0]});g.links.new(mx.outputs[0],go.inputs[0]);g.links.new(c,go.inputs[1]);return g
FOGG=refog();jlib.FOG=FOGG
# ---------------------------------------------------------------- geometry-node wind + scatter
def gtree(name,extra=()):
    g=bpy.data.node_groups.new(name,'GeometryNodeTree');g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    for n,t,d in extra:
        s=g.interface.new_socket(n,in_out='INPUT',socket_type=t)
        if d is not None:s.default_value=d
    g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry');N=NT(g);return g,N,N.n('NodeGroupInput'),N.n('NodeGroupOutput')
def tm(N,k):return N.m('MULTIPLY',N.n('GeometryNodeInputSceneTime').outputs['Frame'],k)
def nvec(N,vec,scale,w):
    k=N.n('ShaderNodeTexNoise',{'Vector':vec,'Scale':scale,'Detail':1.},noise_dimensions='4D');N.t.links.new(w,k.inputs['W']);return N.n('ShaderNodeVectorMath',{0:k.outputs[1],1:(.5,.5,.5)},operation='SUBTRACT').outputs[0]
vm=lambda N,op,a,b:N.n('ShaderNodeVectorMath',{0:a,1:b},operation=op).outputs[0]
vs=lambda N,a,f:N.n('ShaderNodeVectorMath',{0:a,'Scale':f},operation='SCALE').outputs[0]
def flutter():
    """tips move most: slow gust bend + quick leaf tremble. Amp in object units, Freq in 1/units"""
    g,N,gi,go=gtree('POV_WIND_Flutter',[('Bend','NodeSocketFloat',.12),('Tremble','NodeSocketFloat',.03),('Freq','NodeSocketFloat',6.),('Reach','NodeSocketFloat',.6),('Seed','NodeSocketFloat',0.)])
    p=N.n('GeometryNodeInputPosition').outputs[0];L=N.n('ShaderNodeVectorMath',{0:p},operation='LENGTH').outputs['Value'];w=N.m('POWER',N.m('MINIMUM',N.m('DIVIDE',L,gi.outputs['Reach']),1.5),1.6)
    a=vs(N,nvec(N,p,N.m('MULTIPLY',gi.outputs['Freq'],.16),N.m('ADD',tm(N,.050),gi.outputs['Seed'])),N.m('MULTIPLY',gi.outputs['Bend'],2.2));b=vs(N,nvec(N,p,gi.outputs['Freq'],N.m('ADD',tm(N,.17),gi.outputs['Seed'])),N.m('MULTIPLY',gi.outputs['Tremble'],2.2))
    sp=N.n('GeometryNodeSetPosition',{'Geometry':gi.outputs[0],'Offset':vs(N,vm(N,'ADD',a,b),w)});g.links.new(sp.outputs[0],go.inputs[0]);return g
def scat():
    g,N,gi,go=gtree('POV_WIND_Scatter',[('Assets','NodeSocketCollection',None),('Sway','NodeSocketFloat',.09)])
    at=lambda n,t:next(o for o in N.n('GeometryNodeInputNamedAttribute',{'Name':n},data_type=t).outputs if o.enabled)
    p=N.n('GeometryNodeInputPosition').outputs[0];ci=N.n('GeometryNodeCollectionInfo',{'Collection':gi.outputs['Assets'],'Separate Children':True,'Reset Children':True})
    trav=vm(N,'ADD',vs(N,p,.33),N.n('ShaderNodeCombineXYZ',{0:tm(N,-.030),1:tm(N,.012)}).outputs[0])   # gust front travelling through the canyon
    tilt=vm(N,'MULTIPLY',vm(N,'ADD',nvec(N,trav,1.,tm(N,.02)),vs(N,nvec(N,p,2.5,tm(N,.085)),.45)),(1,1,.5));tilt=vs(N,tilt,N.m('MULTIPLY',gi.outputs['Sway'],4.))
    r0=N.n('FunctionNodeEulerToRotation',{0:at('rot','FLOAT_VECTOR')}).outputs[0];r1=N.n('FunctionNodeEulerToRotation',{0:tilt}).outputs[0];rr=N.n('FunctionNodeRotateRotation',{0:r0,1:r1},rotation_space='GLOBAL').outputs[0]
    m2p=N.n('GeometryNodeMeshToPoints',{0:gi.outputs[0]}).outputs[0]
    i=N.n('GeometryNodeInstanceOnPoints',{'Points':m2p,'Instance':ci.outputs[0],'Pick Instance':True,'Instance Index':at('idx','INT'),'Rotation':rr,'Scale':at('scl','FLOAT')});g.links.new(i.outputs[0],go.inputs[0]);return g
G_F,G_S=flutter(),scat()
def setin(md,**k):
    for it in md.node_group.interface.items_tree:
        if it.item_type=='SOCKET' and it.in_out=='INPUT' and it.name in k:
            pr=getattr(md,'properties',None)
            try:md[it.identifier]=k[it.name]
            except Exception:getattr(pr.inputs,it.identifier).value=k[it.name]
def wind(o,**k):md=o.modifiers.new('Wind','NODES');md.node_group=G_F;setin(md,Seed=float(rng.uniform(0,90)),**k);return o
KIND={}
for kn,names,wk in[('Fern',['FernPlant_%d'%i for i in range(4)],dict(Bend=.10,Tremble=.016,Freq=9.,Reach=.5)),('Palm',['PalmPlant_%d'%i for i in range(3)],dict(Bend=.13,Tremble=.022,Freq=7.,Reach=.7)),('Clump',['BroadClump_%d'%i for i in range(5)],dict(Bend=.06,Tremble=.018,Freq=9.,Reach=.4)),
    ('Moss',['HangingMoss_%d'%i for i in range(5)],dict(Bend=.13,Tremble=.018,Freq=5.,Reach=.8)),('Root',['HangingRoots_%d'%i for i in range(4)],dict(Bend=.16,Tremble=.0,Freq=2.,Reach=1.8)),('Crown',['FoliageMass_%d'%i for i in range(5)],dict(Bend=.09,Tremble=.030,Freq=6.,Reach=1.)),
    ('Bloom',['AlienBloom_%d'%i for i in range(3)],dict(Bend=.08,Tremble=.02,Freq=3.,Reach=1.)),('Spore',['Spore_%d'%i for i in range(3)],dict(Bend=.1,Tremble=.0,Freq=1.,Reach=1.))]:
    c=coll('SRC_'+kn,SRC)
    for n in names:wind(obj(AST['AST_'+n],c,'SRC_'+n),**wk)
    KIND[kn]=(c,len(names))
PTS={}
def shipview(p,s):      # keep the canyon / waterfall window open in the upper part of shot B (pirate ship entrance)
    for f in SH['B'][2][9::3]:
        x,y,d=proj(f,np.asarray(p,float))
        if 0<d<12.5 and 470-900*s/d<x<1480+900*s/d and -60<y<500+500*s/d:return True
    return False
def put(kind,layer,p,eul,s):
    if layer.name in('POV_04_Canopy','POV_03_Vegetation') and shipview(p,s*(.9 if kind in('Crown','Moss') else .5)):return
    k=PTS.setdefault((kind,layer.name),[layer,[],[],[]]);k[1].append(p);k[2].append(eul);k[3].append(s)
def flush(sway):
    n=0
    for (kind,_),(c,p,e,s) in PTS.items():
        me=bpy.data.meshes.new('PTS_%s'%kind);me.vertices.add(len(p));me.vertices.foreach_set('co',np.array(p,np.float32).ravel())
        for nm,ty,key,v in(('rot','FLOAT_VECTOR','vector',np.array(e,np.float32)),('scl','FLOAT','value',np.array(s,np.float32)),('idx','INT','value',rng.integers(0,KIND[kind][1],len(p)).astype(np.int32))):me.attributes.new(nm,ty,'POINT').data.foreach_set(key,v.ravel())
        o=obj(me,c,'SCATTER_%s_%s'%(kind,c.name[4:]));md=o.modifiers.new('WindScatter','NODES');md.node_group=G_S;setin(md,Assets=KIND[kind][0],Sway=sway.get(kind,.09));n+=len(p)
    print('instances',n)
def eul_up(up,yaw):
    up=nz(np.asarray(up,float));a=np.array([math.cos(yaw),math.sin(yaw),0.]);x=nz(a-up*(a@up));y=np.cross(up,x);return tuple(Matrix(np.stack([x,y,up],1).tolist()).to_euler())
# ---------------------------------------------------------------- CAMERAS first: everything near is dressed around their paths
def smooth(x):x=np.clip(x,0,1);return x*x*(3-2*x)
FR=28
def pathA(i):
    t=i/(FR-1.);s=.5-.5*np.cos(np.pi*(.08+.84*t));s=(s-.0157)/.9686      # pendulum speed profile
    pos=np.array([-1.35+1.75*s,-2.7+4.1*s,.62-1.15*np.sin(np.pi*(.12+.78*s))+.62*s]);look=np.array([2.3-.2*s,17.,.55+1.0*smooth((t-.25)/.6)]);look[0]+=3.2*(1-smooth(t/.55))
    return pos,look,np.radians(-9+15*smooth(t)+1.2*np.sin(t*9))
def pathB(i):
    t=i/(FR-1.);s=smooth(.06+.88*t);s=(s-.0104)/.9611*.0+smooth(t)*.55+t*.45
    pos=np.array([5.0-2.5*s+.25*np.sin(np.pi*s),-1.2+3.9*s,-.72+.30*np.sin(np.pi*s*.9)+.10*s]);look=np.array([-1.9+.5*s,16.,-.55+.9*smooth(t)]);look[0]-=2.6*(1-smooth(t/.6))
    return pos,look,np.radians(6-9*smooth(t)+1.1*np.sin(t*8+1))
def orient(pos,look,roll):return (Vector(look)-Vector(pos)).to_track_quat('-Z','Y')@Matrix.Rotation(-roll,4,'Z').to_quaternion()
SH={};SH0={'A':73,'B':261}
for tag,f0,fn,foc in(('A',73,pathA,4.2),('B',261,pathB,4.6)):
    c=bpy.data.cameras.new('CAM_POV_'+tag);c.lens=28;c.sensor_width=36;c.clip_start=.02;c.clip_end=500;c.dof.use_dof=True;c.dof.focus_distance=foc;c.dof.aperture_fstop=8;o=bpy.data.objects.new(c.name,c);C_c.objects.link(o);o.rotation_mode='QUATERNION';fr=[];pq=None
    for i in range(-1,FR+1):
        p,l,r=fn(i);q=orient(p,l,r)
        if pq and q.dot(pq)<0:q=-q
        pq=q.copy();o.location=p;o.rotation_quaternion=q;o.keyframe_insert('location',frame=f0+i);o.keyframe_insert('rotation_quaternion',frame=f0+i)
        if 0<=i<FR:fr.append((np.array(p),np.array(q.to_matrix())))
    SH[tag]=(o,f0,fr);m=sc.timeline_markers.new('POV_%s_src%d-%d'%(tag,f0-1,f0+FR-2),frame=f0);m.camera=o
def proj(fr,P):  # world pts -> px,py,depth
    q=(P-fr[0])@fr[1];d=-q[...,2];dd=np.where(d>.02,d,np.nan);return 960+q[...,0]/dd/W_*1920,540-q[...,1]/dd/W_*1920,d
# moon: one fixed world direction. Openings in the leaf roof put pools of light at chosen points of each path
MOON=nz(np.array([-.58,.27,-.77]));POOLS=[]
for tag,marks in(('A',[(5,.5),(12.5,.32),(20,.62),(27,.55)]),('B',[(3,.5),(11,.36),(18,.42),(26,.7)])):
    for i,rad in marks:f=SH[tag][2][min(int(i),27)];POOLS.append((f[0]+f[1]@np.array([.10,-.12,-.75]),rad))
POOLS+=[(np.array([-2.9,4.6,-1.9]),.8),(np.array([3.4,5.6,-1.8]),.7),(np.array([.2,7.5,POOLZ_:=-2.75]),1.1),(np.array([-4.2,8.4,-1.6]),.7),(np.array([4.6,9.4,-1.9]),.8)]
CL=(975,535,250,215)            # px ellipse that must stay open: crosshair + muzzle
def zone_hit(tag,P,dr=None):   # P (...,3) -> (frames,...) bool: inside rifle block, hand strip, sight ellipse, ship window (raw px)
    out=[];see=[];dep=[];P0=P
    for i,f in enumerate(SH[tag][2]):
        P=P0 if dr is None else P0+dr[i]
        with np.errstate(invalid='ignore',divide='ignore'):
            x,y,d=proj(f,P);b=((x>940)&(x<1560)&(y>400)&(y<1100))|((x>30)&(x<470)&(y>0)&(y<1080))|(((x-CL[0])/CL[2])**2+((y-CL[1])/CL[3])**2<1)
            if tag=='B' and i>9:b|=(x>560)&(x<1420)&(y>60)&(y<430)
            b|=np.linalg.norm(P-f[0],axis=-1)<.22;b|=(d>.02)&(d<.85)&(x>-150)&(x<2070)&(y>-150)&(y<1230);out.append(b);see.append((x>0)&(x<1920)&(y>0)&(y<1080)&(d>.1));dep.append(d.astype(np.float32))
    return np.array(out),np.array(see),np.array(dep)
def plan_boughs(tag,n,seed):
    r=np.random.default_rng(seed);C=[];K=[];D=[]
    for _ in range(4200):
        i=int(r.integers(1,28));ty=r.choice(3,p=[.5,.22,.28]);d=r.uniform(1.0,2.6)
        if ty==0:y0=r.uniform(-150,900);q=[(2700,y0-r.uniform(200,500),d*1.05),(2250,y0-r.uniform(0,200),d),(1930,y0,d),(r.uniform(1600,1760),y0+r.uniform(20,220),d*1.03)]
        elif ty==1:x0=r.uniform(900,1800);q=[(x0+900,-700,d*1.1),(x0+500,-330,d),(x0+200,-120,d),(x0,r.uniform(-40,120),d*1.04)]
        else:x0=r.uniform(560,860);q=[(x0+r.uniform(100,700),2100,d*.95),(x0+r.uniform(0,250),1600,d),(x0+r.uniform(-60,60),1250,d),(x0,r.uniform(880,1020),d*1.05)]
        f=SH[tag][2][i];u=r.choice([0.,.03,.06,.10,.15]);ax=(f[1][:,0]*[1,1,0],np.array([0,0,1.]),np.array([0,0,-1.]))[ty];D.append([ax*u*(i-k_) for k_ in range(28)]);C.append([f[0]+f[1]@np.array([(a-960)/1920*W_*e,(540-b)/1920*W_*e,-e]) for a,b,e in q]);K.append(ty)
    C=np.array(C);K=np.array(K);D=np.array(D);t=np.linspace(0,1,28);a=C[:,:,None]           # Catmull-like sample
    S=np.stack([np.stack([np.interp(t,np.linspace(0,1,4),c[:,k]) for k in range(3)],-1) for c in C]);off=r.normal(0,.16,(6,3));off[:,2]-=.12
    dd=D.transpose(1,0,2);H,V,_=zone_hit(tag,S,dd[:,:,None]);good=~H.any((0,2));L=S[:,:,None]+off;HL,VL,DL=zone_hit(tag,L,dd[:,:,None,None]);free=~HL.any(0);cov=((VL&free[None])*.004/np.maximum(DL,.4)**2).sum((2,3)).astype(float)
    cov[:,~good]=0;cur=np.zeros(28);pick=[];cap=.09
    for _ in range(n):
        g=(np.minimum(cur[:,None]+cov,cap)-np.minimum(cur[:,None],cap)-.35*np.maximum(cur[:,None]+cov-.22,0)).sum(0)*np.array([1.,.95,1.])[K]
        j=int(g.argmax())
        if g[j]<=.02:break
        pick.append(j);cur+=cov[:,j]
    print('BOUGH PLAN',tag,'kinds',K[pick],'cover%',np.round(cur*100).astype(int).tolist());return [(C[j],D[j]) for j in pick]
BPLAN={t_:plan_boughs(t_,8,s_) for t_,s_ in(('A',11),('B',12))}
for t_ in 'AB':
    for c_,_ in BPLAN[t_]:POOLS.append((c_[2]*.4+c_[3]*.6+np.array([0,0,-.1]),.46))
    f_=SH[t_][2][17];fw_=nz(-f_[1][:,2]*[1,1,0]);POOLS.append((f_[0]+fw_*.9-np.cross(fw_,[0,0,1.])*1.02,.42))     # moon patch on the bark that passes on the cable side
def beamdist(p):     # distance of a point to the axis of every pool beam, minus its radius
    p=np.asarray(p,float);return min(np.linalg.norm((p-c)-MOON*((p-c)@MOON))-r for c,r in POOLS if (p-c)@MOON<0) if any((p-c)@MOON<0 for c,r in POOLS) else 9
# ---------------------------------------------------------------- canyon : one continuous wall + rim plateau, terrain, no gaps
rock=M('MAT_WetRock_Moss')
FALLS=[(-.6,2.5,0),(-8.2,.75,1),(7.6,.6,2)]           # x, width, id
def wallshape():
    nu,nw,npl=900,420,60;th=np.linspace(np.radians(-28),np.radians(208),nu);X0=15.5*np.cos(th);Y0=2.5+15.*np.sin(th)
    top=6.9+1.8*fbm(np.stack([X0*.22,Y0*.22,0*X0],-1),3)-2.9*np.exp(-((X0+.6)/3.4)**2)*(Y0>5)-1.6*np.exp(-((X0+8.2)/1.6)**2)*(Y0>5)-1.5*np.exp(-((X0-7.6)/1.4)**2)*(Y0>5)
    t=np.linspace(0,1,nw);TH,T=np.meshgrid(th,t,indexing='ij');Z=-4.2+(top[:,None]+4.2)*T;out=np.stack([np.cos(TH),np.sin(TH),0*TH],-1);base=np.stack([15.5*np.cos(TH),2.5+15*np.sin(TH),Z],-1);q=base*.42+31.7
    wp=np.stack([fbm(q*.9+3,3),fbm(q*.9+11,3),fbm(q*.9+29,3)],-1)*.6;big=fbm((q+wp)*np.array([1,1,.6]),4);rid=ridged((q+wp)*np.array([2.4,2.4,.8]),5);st=Z*.95+big*2.2+wp[...,2]*2;led=st-np.floor(st);led=np.where(led<.82,led/.82,(1-led)/.18)*.45
    h=1.0*(big*1.8+rid*.9+led+.16*fbm(q*9,5));V=base-out*(h[...,None]+.9*((1-T)**2)[...,None]);V[...,2]+=.3*fbm(q*2+50,3)
    k=np.linspace(0,1,npl)[1:];edge=V[:,-1:];o2=out[:,-1:];PL=edge+o2*(k**1.3*16)[None,:,None];PL[...,2]+=.5*fbm(PL*.5,4)-.5*fbm(edge*.5,4)+k[None]*2.2
    return np.concatenate([V,PL],1),nw
ck=os.path.join(ROOT,'.cache');os.makedirs(ck,exist_ok=True)
VW,NWALL=wallshape()
def grid_obj(V,name,c,mat_):
    mb=MB();a,b=V.shape[:2];mb.grids(V[None],np.stack(np.broadcast_arrays(np.linspace(0,1,a)[:,None],np.linspace(0,1,b)[None]),-1));o=obj(mb.mesh(name,[mat_]),c);n=nz(np.cross(np.gradient(V,axis=0),np.gradient(V,axis=1)));return o,n
_,NW=grid_obj(VW,'POV_Canyon_Wall',C_rock,rock)
if (NW[:,:NWALL]*(np.array([0,2.5,0])-VW[:,:NWALL])*np.array([1,1,0])).sum(-1).mean()<0:NW=-NW
POOLZ=-2.75
def hgt(x,y):
    cx=.7*np.sin(y*.32)+.3;half=1.3+3.1*smooth((y-4.5)/4.5);d=np.abs(x-cx)-half;h=POOLZ-.55+1.15*smooth((d+.5)/1.7)+1.9*smooth(d/8.5)+.25*np.maximum(d,0)**.8*.3;q=np.stack([x*.55,y*.55,0*x],-1);return h+.42*fbm(q,5)*smooth((d+.9)/1.2)+.10*ridged(q*3.3,4)
gx,gy=np.meshgrid(np.linspace(-19,19,620),np.linspace(-11,20,520),indexing='ij');VG=np.stack([gx,gy,hgt(gx,gy)],-1);_,NG=grid_obj(VG,'POV_Ground',C_rock,rock)
# boulders in the stream / pool edges
def boulder_mat():
    def f(N):
        ge=N.n('ShaderNodeNewGeometry');po=ge.outputs['Position'];nz_=N.n('ShaderNodeSeparateXYZ',{0:ge.outputs['Normal']}).outputs[2];z=N.n('ShaderNodeSeparateXYZ',{0:po}).outputs[2]
        n1=N.noise(po,2.6,8,.66);n2=N.noise(po,11.,8,.7);n3=N.noise(po,46.,6,.72);cr=N.rng(N.n('ShaderNodeTexVoronoi',{'Vector':N.n('ShaderNodeVectorMath',{0:po,1:N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeTexNoise',{'Vector':po,'Scale':3.,'Detail':5.}).outputs[1],'Scale':.55},operation='SCALE').outputs[0]},operation='ADD').outputs[0],'Scale':2.1},feature='DISTANCE_TO_EDGE').outputs[0],0.,.035,1,0);gr=N.n('ShaderNodeTexVoronoi',{'Vector':po,'Scale':120.}).outputs[0]
        mk=N.rng(N.m('ADD',N.m('MULTIPLY',nz_,.34),N.m('ADD',N.m('MULTIPLY',n1,.75),N.m('MULTIPLY',n2,.55))),.80,.93);mk=N.m('MULTIPLY',mk,N.m('SUBTRACT',1.,N.m('MULTIPLY',cr,.8)));wl=N.rng(N.m('ADD',z,N.m('MULTIPLY',N.m('SUBTRACT',n1,.5),.35)),-2.62,-2.38,1,0);mk=N.m('MULTIPLY',mk,N.m('SUBTRACT',1.,wl))
        c=N.mix(N.rng(n2,.3,.7),col(.014,.016,.018),col(.082,.080,.074));c=N.mix(N.rng(n1,.52,.66),c,col(.050,.040,.028));c=N.mix(N.rng(n3,.62,.70),c,col(.13,.135,.12));c=N.mix(cr,c,col(.006,.006,.006));mo=N.mix(N.rng(n3,.32,.68),col(.010,.021,.007),col(.050,.072,.020));mo=N.mix(N.rng(n2,.55,.75),mo,col(.062,.056,.022));c=N.mix(mk,c,mo);c=N.mix(N.m('MULTIPLY',wl,.6),c,col(.006,.007,.008))
        h=N.m('ADD',N.m('ADD',N.m('MULTIPLY',n2,.8),N.m('MULTIPLY',cr,-.7)),N.m('ADD',N.m('MULTIPLY',n3,.35),N.m('MULTIPLY',N.m('MULTIPLY',gr,mk),-.40)));b=N.n('ShaderNodeBump',{'Strength':1.,'Distance':.045,'Height':h}).outputs[0]
        pw=N.m('MAXIMUM',N.rng(N.noise(po,3.7,4,.6),.54,.62),wl);ro=N.m('ADD',N.m('SUBTRACT',.62,N.m('MULTIPLY',pw,.40)),N.m('MULTIPLY',N.m('SUBTRACT',n3,.5),.25));ro=N.m('ADD',N.m('MULTIPLY',ro,N.m('SUBTRACT',1.,mk)),N.m('MULTIPLY',mk,.86))
        return N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':ro,'Coat Weight':N.m('MULTIPLY',N.m('MULTIPLY',pw,N.m('SUBTRACT',1.,mk)),.6),'Coat Roughness':.09,'Normal':b}).outputs[0]
    return mat('POV_BoulderRock',f)
brock=boulder_mat()
def boulder(p,r,k):
    th=np.linspace(0,2*np.pi,220);ph=np.linspace(.02,np.pi-.02,130);T,Q=np.meshgrid(th,ph,indexing='ij');d=np.stack([np.cos(T)*np.sin(Q),np.sin(T)*np.sin(Q),-np.cos(Q)],-1)
    h=1+.42*fbm(d*1.2+k*3.1,4)+.26*(ridged(d*1.7+k,5)-.4)+.09*ridged(d*5.5+k*2,4)+.035*fbm(d*17+k,4);q=np.random.default_rng(900+k)
    for _ in range(7):          # broken flat faces
        a=nz(q.normal(0,1,3));m=(d@a)*h;c_=q.uniform(.62,.92);h=np.where(m>c_,h-(m-c_)*.82/np.maximum(d@a,.25),h)
    V=p+d*(h*r)[...,None]*np.array([1.2,1,.68]);V[-1]=V[0];mb=MB();mb.grids(V[None],np.zeros((220,130,2)));obj(mb.mesh('POV_Boulder_%02d'%k,[brock]),C_rock);return V
BO=[boulder(np.array([x,y,POOLZ+z]),r,k) for k,(x,y,z,r) in enumerate([(-3.6,6.6,-.05,.75),(-2.5,8.8,-.1,.5),(3.4,7.6,0,.95),(4.7,9.6,0,1.1),(1.5,11.8,-.15,.6),(-1.6,13.6,.0,.95),(.7,13.9,-.1,.8),(-4.6,11.4,0,1.2),(2.5,4.1,.0,.6),(-1.2,3.0,-.05,.45),(6.1,6.2,.25,.8),(-5.6,8.2,.3,.9),(3.0,13.4,0,.7),(1.9,5.6,-.1,.35)])]
# ---------------------------------------------------------------- vegetation on surfaces
def scatter(V,Nn,kind,n,s0,s1,layer,tilt=.6,nzr=(-.3,1),clump=0,hang=False,ok=None,lift=0,seedv=0):
    P=V.reshape(-1,3);Q=Nn.reshape(-1,3);m=(Q[:,2]>nzr[0])&(Q[:,2]<nzr[1])&(P[:,2]>POOLZ+.03)
    if clump:m&=fbm(P*.8+40+seedv,3)>clump-.35
    if ok is not None:m&=ok(P)
    I=np.flatnonzero(m)
    if not len(I):return
    for i in rng.choice(I,min(n,len(I)),False):
        s=math.exp(rng.uniform(math.log(s0),math.log(s1)));u=(0,0,1) if hang else nz(Q[i]*tilt+np.array([0,0,1.])*(1-tilt)+rng.normal(0,.10,3));p=P[i]+Q[i]*lift*s
        if min(np.linalg.norm(p-f[0]) for t in SH for f in SH[t][2][::3])<.85+.55*s:continue        # never grow into the lens
        put(kind,layer,p,eul_up(u,rng.uniform(0,6.28)),s)
nofall=lambda P:np.all([~((np.abs(P[:,0]-x)<w*.5+.28)&(P[:,1]>7)) for x,w,_ in FALLS],0)
w=VW[:,:NWALL];nw=NW[:,:NWALL]
scatter(w,nw,'Fern',1150,.7,2.1,C_veg,.62,(-.2,1),.2,ok=nofall);scatter(w,nw,'Palm',300,.8,1.9,C_veg,.55,(0,1),.2,ok=nofall);scatter(w,nw,'Clump',800,.8,2.2,C_veg,.6,(-.15,1),.15,ok=nofall);scatter(w,nw,'Moss',1050,.8,2.8,C_veg,nzr=(-1,.35),hang=True,lift=.05,clump=.15,ok=nofall);scatter(w,nw,'Root',130,.6,1.7,C_veg,nzr=(-1,.15),hang=True,lift=.1,ok=nofall);scatter(w,nw,'Crown',420,.3,.85,C_veg,.5,(-.1,1),.2,ok=nofall)
right=lambda P:nofall(P)&(P[:,0]>1.6)&(P[:,1]>2)&(P[:,2]<5.5)
scatter(w,nw,'Fern',520,.8,1.9,C_veg,.62,(-.3,1),0,ok=right,seedv=7);scatter(w,nw,'Clump',420,.9,2.2,C_veg,.6,(-.25,1),0,ok=right,seedv=7);scatter(w,nw,'Moss',260,.9,2.4,C_veg,nzr=(-1,.35),hang=True,lift=.05,ok=right,seedv=7)
pl=VW[:,NWALL:];npl_=NW[:,NWALL:].copy();npl_[...,2]=np.abs(npl_[...,2])
rimok=lambda P:np.all([~((np.abs(P[:,0]-x*np.maximum(P[:,1],1)/16.)<w*.7+.5)&(P[:,1]>9)) for x,w,_ in FALLS],0)
scatter(pl,npl_,'Crown',620,.9,2.6,C_veg,.15,(-1,1),ok=rimok);scatter(pl[:,:25],npl_[:,:25],'Palm',160,1.4,3.2,C_veg,.1,(-1,1),ok=rimok);scatter(pl[:,:14],npl_[:,:14],'Moss',220,1.,3.,C_veg,hang=True,nzr=(-1,1),ok=rimok)
g0=NG.copy();g0[...,2]=np.abs(g0[...,2])
cor=lambda P:(np.abs(P[:,0]-.5)<9.5)&(P[:,1]>-2.5)&(P[:,1]<15.5)
scatter(VG,g0,'Fern',2300,.45,1.25,C_veg,.35,(.2,1),.1,ok=cor);scatter(VG,g0,'Palm',420,.55,1.35,C_veg,.25,(.2,1),.15,ok=cor);scatter(VG,g0,'Clump',1500,.45,1.25,C_veg,.35,(.2,1),.1,seedv=9,ok=cor);scatter(VG,g0,'Fern',5200,.16,.42,C_veg,.4,(.1,1),seedv=4,ok=cor);scatter(VG,g0,'Clump',2600,.14,.36,C_veg,.4,(.1,1),seedv=6,ok=cor);scatter(VG,g0,'Fern',700,.6,1.4,C_veg,.35,(.2,1))
for V in BO:
    n=nz(V-V.mean((0,1)));scatter(V,n,'Fern',34,.12,.42,C_veg,.5,(.15,1));scatter(V,n,'Clump',18,.12,.36,C_veg,.5,(.25,1));scatter(V,n,'Moss',12,.1,.3,C_veg,nzr=(-.6,.3),hang=True)
print('surfaces',time.time()-T0)
# ---------------------------------------------------------------- canopy: trunks, crossing branches, lianas, foliage roof
bark=M('MAT_Bark_Wet');fern=M('MAT_Fern')
def limb(pts,r0,r1,name,c=C_can,n=110,nr=18,seed=0,wob=1.6,bump=.24,w_=None,epi=0):
    q=spline(pts,n);q=q+np.stack([fbm(np.stack([np.arange(n)*.05,0*q[:,0]+k*5+seed,0*q[:,0]],-1),3) for k in range(3)],-1)*r0*wob;org=q[0].copy();mb=MB();tube(mb,q-org,np.linspace(r0,r1,n),nr,0,rib=.11,twist=.9/max(r0,.01),bump=bump,seed=seed)
    if epi:
        j=rng.integers(3,n-3,epi);a=rng.uniform(0,6.28,epi);D=nz(np.stack([np.cos(a),np.sin(a),rng.uniform(-.9,.8,epi)],-1));leaves(mb,q[j]-org+D*r0*.7,D,np.array([.1,-.5,1.]),rng.uniform(.03,.085,epi),.024,6,3,.3,.3,o_small,mat=1)
    o=obj(mb.mesh(name,[bark,fern]),c,None,Matrix.Translation(org))
    if w_:wind(o,**w_)
    return q
TR=[(-5.2,4.2,.42),(6.9,3.4,.46),(-7.6,9.6,.5),(8.6,9.4,.45),(-3.9,-.6,.34),(4.4,12.4,.26)]
for i,(x,y,r) in enumerate(TR):
    z=float(hgt(np.array(x),np.array(y)));lean=rng.uniform(-.6,.6);q=limb([(x,y,z-.4),(x+.1*lean,y,z+1.6),(x+lean*.5,y+.2,z+4.6),(x+lean,y+.3,9.)],r*1.35,r*.7,'POV_Trunk_%d'%i,n=200,nr=54,seed=40+i,wob=.5,bump=.35)
    for k in range(6):   # buttress roots
        a=k*1.047+rng.uniform(-.2,.2);limb([(x+.1*np.cos(a),y+.1*np.sin(a),z+1.0),(x+r*1.2*np.cos(a),y+r*1.2*np.sin(a),z+.3),(x+r*3*np.cos(a),y+r*3*np.sin(a),float(hgt(np.array(x+r*3*np.cos(a)),np.array(y+r*3*np.sin(a))))-.08)],r*.42,r*.12,'POV_Buttress_%d_%d'%(i,k),n=50,nr=16,seed=k+i*7)
    for k in range(16):p=q[rng.integers(40,170)];a=rng.uniform(0,6.28);d=np.array([np.cos(a),np.sin(a),.35]);put('Fern' if k%2 else 'Clump',C_can,p+d*r*.8,eul_up(nz(d+[0,0,.5]),a),rng.uniform(.6,1.3))
BR=[[(-5.2,4.2,3.2),(-3.2,3.2,2.75),(-.6,2.9,2.35),(1.9,3.4,2.75),(4.3,4.0,3.6)],[(-3.9,-.6,2.4),(-2.6,-.2,1.75),(-.9,.15,1.42),(.8,.3,1.60),(2.6,.0,2.5)],[(6.9,3.4,2.6),(5.2,3.0,2.0),(3.6,2.6,1.55),(1.9,2.9,1.75),(.4,3.6,2.6)],[(-7.6,9.6,4.6),(-5.,8.4,4.1),(-2.4,7.8,3.9),(.4,8.2,4.6)],[(8.6,9.4,4.4),(6.2,8.2,3.5),(4.0,7.6,3.3),(2.4,8.,4.3)],[(6.9,3.4,1.6),(5.8,1.8,1.15),(4.4,1.0,.95),(3.0,.9,1.25),(1.6,1.0,2.2)]]
for i,p in enumerate(BR):
    q=limb(p,.115 if i<3 else .10,.035,'POV_Branch_%d'%i,n=140,nr=22,seed=60+i,epi=170,w_=dict(Bend=.035,Tremble=.004,Freq=1.5,Reach=4.))
    for k in range(40):
        a=q[rng.integers(14,136)];u=rng.random()
        near=min(np.linalg.norm(a-f[0]) for t in SH for f in SH[t][2][::3])
        if u<.42:
            if near>.8:put('Moss',C_can,a,eul_up((0,0,1),rng.uniform(0,6.28)),rng.uniform(.35,.8))
        elif u<.72 and near>1.6:put('Crown',C_can,a+rng.normal(0,.2,3)+[0,0,.25],eul_up((0,0,1),rng.uniform(0,6.28)),rng.uniform(.28,.55))
        elif near>1.:put('Fern',C_can,a+[0,0,.03],eul_up((rng.normal(0,.3),rng.normal(0,.3),1),rng.uniform(0,6.28)),rng.uniform(.4,.85))
for k in range(720):  # leaf roof, thinner over the moon gap
    x,y=rng.uniform(-9,15),rng.uniform(-7,7.5);z=rng.uniform(3.7,6.6)
    if abs(x-.03*y)<1.4+.22*y and y>1 and rng.random()<.75:continue
    sz=rng.uniform(.6,1.35)
    if beamdist((x,y,z))<sz*.62 and rng.random()<.97:continue
    put('Crown',C_can,(x,y,z),eul_up((rng.normal(0,.15),rng.normal(0,.15),1),rng.uniform(0,6.28)),sz)
WL=dict(Bend=.16,Tremble=.0,Freq=1.2,Reach=2.5)
LI=[[(-3.6,2.6,4.2),(-2.3,3.6,1.9),(-.7,4.7,1.25),(1.0,5.6,1.75),(2.6,6.2,4.2)],[(3.2,4.4,4.4),(3.9,5.6,1.7),(5.0,6.6,.9),(6.3,7.2,1.6),(7.3,7.8,4.4)],[(-7.,7.,4.8),(-5.6,7.6,1.9),(-3.9,8.6,1.2),(-2.3,9.4,2.),(-1.9,9.8,4.9)],[(1.6,1.2,3.4),(2.6,2.2,1.35),(3.7,3.4,.95),(4.7,4.3,1.6),(5.3,5.,4.)],[(-5.,1.,3.6),(-3.6,1.8,1.4),(-2.5,2.5,.95),(-1.9,3.4,1.5),(-1.7,4.4,3.7)]]
for i,p in enumerate(LI):limb(p,.036,.026,'POV_Liana_Arc_%d'%i,n=200,nr=18,seed=80+i,epi=210,w_=WL,wob=2.4)
for i in range(34):
    y=rng.uniform(1.6,12);x=rng.uniform(-6.5,6.5);
    if abs(x+.2)<1.3+.05*y:continue
    z1=rng.uniform(-1.2,1.2);limb([(x,y,5.),(x+.05,y,3.),(x-.05,y+.05,1.6),(x+rng.uniform(-.1,.1),y,z1)],rng.uniform(.007,.016),.005,'POV_Liana_Hang_%02d'%i,n=90,nr=9,seed=100+i,epi=60,w_=dict(Bend=.22,Tremble=.0,Freq=1.2,Reach=3.))
# pathside structures: one fallen giant + one standing tree per shot, every near plant is rooted on them (POV_SET -> always behind the rifle)
C_path=coll('POV_07_Pathside',SET);NEARB=[]
def Wp(tag,i,px,py,d):f=SH[tag][2][i];return f[0]+f[1]@np.array([(px-960)/1920*W_*d,(540-py)/1920*W_*d,-d])
def lensok(p,m):return min(np.linalg.norm(p-f[0]) for f in SH['A'][2]+SH['B'][2])>m
def dress(q,r0,plan,seed,topbias=1.):
    r=np.random.default_rng(seed);T=nz(np.gradient(q,axis=0))
    for kind,n,s0,s1,up in plan:
        for _ in range(n*6):
            if n<=0:break
            k=r.integers(3,len(q)-3);a=r.uniform(0,6.283);d=r.normal(0,1,3);d=nz(d-T[k]*(d@T[k]));
            if kind=='Moss':d[2]=-abs(d[2])*.6;d=nz(d)
            elif d[2]<up:continue
            sz=math.exp(r.uniform(math.log(s0),math.log(s1)));p=q[k]+d*r0*.92
            if not lensok(p,.42+.42*sz):continue
            put(kind,C_path,p,eul_up((0,0,1) if kind=='Moss' else nz(d*.65+np.array([0,0,.7])),r.uniform(0,6.28)),sz);n-=1
for tag,side,zoff in(('A',1,-.62),('B',1,-.60)):
    fr=SH[tag][2];z0=min(f[0][2] for f in fr)+zoff;P=[]
    for i,o_,lift in((0,1.10,-.05),(9,1.12,.0),(18,1.16,.02),(27,1.30,-.05)):
        f=fr[i];fw=nz(-f[1][:,2]*[1,1,0]);rt=np.cross(fw,[0,0,1.]);p=f[0]+rt*side*o_;p[2]=z0+lift;P.append(p)
    a=P[0]-(P[1]-P[0])*1.6;fw=nz((P[3]-P[2])*[1,1,0]);e1=P[3]+fw*1.5+rt*.35;e1[2]=z0-.25;e2=P[3]+fw*3.4+rt*1.0;e2[2]=float(hgt(np.array(e2[0]),np.array(e2[1])))+.1
    q=limb([a]+P+[e1,e2],.27,.17,'POV_FallenGiant_'+tag,C_path,n=260,nr=64,seed=200+ord(tag),wob=.35,bump=.42,epi=520)
    dress(q,.24,[('Fern',26,.30,.72,.1),('Clump',22,.30,.75,.1),('Fern',95,.10,.26,-.2),('Clump',60,.10,.24,-.2),('Moss',46,.18,.45,0),('Palm',5,.4,.65,.4)],300+ord(tag))
    for i,dd in((7,.9),(17,1.0),(26,1.2)):
        j=np.argmin(np.linalg.norm(q-(fr[i][0]+(-fr[i][1][:,2])*dd),axis=1));p=q[j]+np.array([0,0,.27]);NEARB.append((p,.115))
    # standing tree on the cable side, passes close at two thirds of the move
    f=fr[17];fw=nz(-f[1][:,2]*[1,1,0]);rt=np.cross(fw,[0,0,1.]);c=f[0]+fw*.9-rt*1.28;zg=float(hgt(np.array(c[0]),np.array(c[1])))
    q=limb([(c[0]-.1,c[1],zg-.4),(c[0],c[1],zg+1.),(c[0]+.03,c[1]+.05,zg+3.),(c[0]-.25,c[1]+.1,zg+5.2),(c[0]-.5,c[1],zg+8.)],.30,.20,'POV_SideTree_'+tag,C_path,n=240,nr=64,seed=230+ord(tag),wob=.3,bump=.45,epi=160)
    qq=q[(q[:,2]>-2.2)&(q[:,2]<2.6)];dress(qq,.25,[('Fern',16,.28,.6,-.9),('Clump',12,.25,.5,-.9),('Fern',46,.10,.22,-1),('Moss',22,.2,.5,0)],330+ord(tag))
    k=np.argmin(np.abs(qq[:,2]-(f[0][2]-.35)));NEARB.append((qq[k]+rt*.30-fw*.12,.11))
print('pathside blooms',[tuple(np.round(p,2)) for p,h in NEARB])
flush({'Fern':.10,'Palm':.09,'Clump':.10,'Moss':.13,'Root':.07,'Crown':.05});PTS.clear()
print('plants',time.time()-T0)
# ---------------------------------------------------------------- water
def fall_mat(H):
    m=bpy.data.materials.new('POV_Waterfall');m.use_nodes=True;m.node_tree.nodes.clear();N=NT(m.node_tree);s=N.n('ShaderNodeSeparateXYZ',{0:N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]});oi=N.n('ShaderNodeObjectInfo').outputs['Random'];y=N.m('SUBTRACT',s.outputs[1],N.time(.0385))
    st=lambda fx,fy,k,det:N.noise(N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',s.outputs[0],fx),1:N.m('MULTIPLY',y,fy),2:N.m('MULTIPLY',oi,k)}).outputs[0],1.,det,.68)
    a,b,c=st(3.,3.2,40.,5),st(11.,9.,9.,6),st(34.,30.,23.,4);e=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('MULTIPLY',s.outputs[0],2.),1.));mx=N.m('ADD',N.m('MULTIPLY',a,.5),N.m('ADD',N.m('MULTIPLY',b,.33),N.m('MULTIPLY',c,.17)))
    al=N.m('MULTIPLY',N.m('MULTIPLY',N.rng(mx,.455,.615),N.rng(e,.1,1.,1,0)),N.rng(s.outputs[1],0,.02,.0,1));al=N.m('MULTIPLY',al,N.rng(s.outputs[1],.82,1.,1.,.0))
    d=N.n('ShaderNodeBsdfDiffuse',{0:col(.55,.68,.78)});g=N.n('ShaderNodeBsdfGlossy',{0:col(.7,.8,.9),1:.18});dg=N.n('ShaderNodeMixShader',{0:.07,1:d.outputs[0],2:g.outputs[0]});t=N.n('ShaderNodeBsdfTranslucent',{0:col(.45,.62,.76)});dt=N.n('ShaderNodeMixShader',{0:.4,1:dg.outputs[0],2:t.outputs[0]});em=N.n('ShaderNodeEmission',{0:col(.17,.40,.66),1:N.rng(mx,.42,.66,.03,.34)});ad=N.n('ShaderNodeAddShader',{0:dt.outputs[0],1:em.outputs[0]})
    o=N.n('ShaderNodeMixShader',{0:N.m('MULTIPLY',al,.8),1:N.n('ShaderNodeBsdfTransparent').outputs[0],2:ad.outputs[0]});m.node_tree.links.new(o.outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0]);return m
MF=fall_mat(8);IMP=[]
for x0,wd,fi in FALLS:
    r=np.random.default_rng(500+fi);nr_=(np.abs(w[...,0]-x0)<wd*.6)&(w[...,1]>8);zt=np.percentile(w[:,-1][nr_[:,-1]][:,2],50)+.05;nn=300;z=np.linspace(zt,POOLZ-.1,nn);t=np.linspace(0,1,nn);ys=[]
    for a in z:q=nr_&(np.abs(w[...,2]-a)<.14);ys.append(w[...,1][q].min() if q.any() else np.nan)
    ys=np.array(ys);ys=np.interp(z[::-1],z[::-1][~np.isnan(ys[::-1])],ys[::-1][~np.isnan(ys[::-1])])[::-1];y0=np.minimum.accumulate(ys);y0=np.convolve(np.pad(y0,8,'edge'),np.ones(17)/17,'valid')-.22;led=[.33,.66]
    def add(k,x1,ww0,a0,a1,dep,nm):
        X=np.full(nn,x0+x1);ww=np.full(nn,ww0);y=y0-dep
        for le in led:
            m=smooth((t-le+.02)/.22);X=X+m*(r.normal(0,.03)+x1*.20)*wd;ww=ww*(1+m*r.uniform(.02,.16));y=y-m*.10-.07*np.exp(-((t-le-.03)/.05)**2)*(1+dep)
        X=X+.05*fbm(np.stack([t*6,0*t+k*3.1,0*t+fi],-1),3);ww=ww*(1+.55*fbm(np.stack([t*9,0*t+k*5.3,0*t+9],-1),3));s_=np.linspace(-1,1,17);S,_=np.meshgrid(s_,t);on=(t>=a0)&(t<=a1);Vv=np.stack([X[:,None]+S*ww[:,None]*.5,y[:,None]-.24*(1-S**2)*ww[:,None],np.broadcast_to(z[:,None],S.shape)],-1)[on];mb=MB();mb.grids(Vv[None],np.stack([S*.5+.5,np.broadcast_to(t[:,None],S.shape)],-1)[on]);obj(mb.mesh('POV_Fall%d_%s%02d'%(fi,nm,k),[MF]),C_water)
    for k in range(9):add(k,r.normal(0,.24)*wd,wd*r.uniform(.22,.5),0,1,.03*k,'Veil')
    for k in range(84 if fi==0 else 26):a0=0. if k<18 else float(r.choice(led));add(k,np.clip(r.normal(0,.26),-.52,.52)*wd,wd*r.uniform(.05,.2),a0,min(1,a0+r.uniform(.35,1.)),r.uniform(.05,.35),'Strand')
    IMP.append((x0,float(y0[-1])-.35,wd,zt,float(y0[0]),led))
def gdrops():
    """individually falling water beads: per-point start, fall height, phase, rate -> looping ballistic drop"""
    g,N,gi,go=gtree('POV_FallingDrops',[('Drop','NodeSocketObject',None)]);at=lambda n,t:next(o for o in N.n('GeometryNodeInputNamedAttribute',{'Name':n},data_type=t).outputs if o.enabled);t=N.m('FRACT',N.m('ADD',at('ph','FLOAT'),N.m('MULTIPLY',N.n('GeometryNodeInputSceneTime').outputs['Frame'],at('rate','FLOAT'))))
    z=N.m('MULTIPLY',N.m('MULTIPLY',N.m('ADD',N.m('MULTIPLY',t,.35),N.m('MULTIPLY',N.m('MULTIPLY',t,t),.65)),at('H','FLOAT')),-1.);dr=vs(N,at('vel','FLOAT_VECTOR'),t);sp=N.n('GeometryNodeSetPosition',{'Geometry':N.n('GeometryNodeMeshToPoints',{0:gi.outputs[0]}).outputs[0],'Offset':vm(N,'ADD',dr,N.n('ShaderNodeCombineXYZ',{2:z}).outputs[0])})
    e=N.m('MINIMUM',N.m('MULTIPLY',N.m('SUBTRACT',t,.045),20.),N.m('MULTIPLY',N.m('SUBTRACT',.955,t),20.));e=N.m('MAXIMUM',N.m('MINIMUM',e,1.),0.);S=N.m('MULTIPLY',at('scl','FLOAT'),e);i=N.n('GeometryNodeInstanceOnPoints',{'Points':sp.outputs[0],'Instance':N.n('GeometryNodeObjectInfo',{'Object':gi.outputs['Drop']}).outputs['Geometry'],'Scale':N.n('ShaderNodeCombineXYZ',{0:S,1:S,2:N.m('MULTIPLY',S,2.4)}).outputs[0]});g.links.new(i.outputs[0],go.inputs[0]);return g
G_D=gdrops();c=coll('SRC_Drop',SRC);mw_=bpy.data.materials.new('POV_WaterBead');mw_.use_nodes=True;mw_.node_tree.nodes.clear();N=NT(mw_.node_tree);b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':col(.6,.78,.9),'Roughness':.08,'Emission Color':col(.18,.42,.68),'Emission Strength':.16});mw_.node_tree.links.new(b.outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0]);mb=MB();mb.grids(BALL*1.,np.zeros((5,5,2)));DROP=obj(mb.mesh('SRC_WaterBead',[mw_]),c)
def drops_obj(name,P,H,rate,scl,vel,c=C_water):
    n=len(P);me=bpy.data.meshes.new(name);me.vertices.add(n);me.vertices.foreach_set('co',np.asarray(P,np.float32).ravel())
    for nm,ty,k,v in(('ph','FLOAT','value',rng.random(n)),('rate','FLOAT','value',rate),('H','FLOAT','value',H),('scl','FLOAT','value',scl),('vel','FLOAT_VECTOR','vector',vel)):me.attributes.new(nm,ty,'POINT').data.foreach_set(k,np.asarray(np.broadcast_to(v,(n,3) if 'VEC' in ty else (n,)),np.float32).ravel())
    o=obj(me,c);md=o.modifiers.new('Falling','NODES');md.node_group=G_D;setin(md,Drop=DROP);return o
for (x,yb,wd,zt,yt,led),n in zip(IMP,(3000,700,600)):
    a=rng.choice([0.]+led,n);z=zt+(POOLZ-zt)*a+.05;H=np.minimum(z-POOLZ,rng.uniform(1.2,4.5,n));P=np.stack([x+np.clip(rng.normal(0,.33,n),-.8,.8)*wd*(1+.4*a),yt+(yb-yt)*a**.5-rng.uniform(0,.35,n),z],-1);drops_obj('POV_FallDrops_%.0f'%x,P,H,1/(24*np.sqrt(2*H/9.8)*1.15),.0075*rng.lognormal(0,.45,n).clip(.4,2.2),np.stack([rng.normal(0,.28,n),-rng.uniform(.05,.75,n),0*a],-1))
n=460;V=VW[:,:NWALL].reshape(-1,3);I=rng.choice(np.flatnonzero((V[:,2]>-.5)&(V[:,1]>1)),n);P=V[I]*[.94,.94,1];H=P[:,2]-POOLZ;drops_obj('POV_CliffDrips',P,H,1/(24*np.sqrt(2*H/9.8)*1.2),.008*rng.uniform(.6,1.6,n),0.)
P=np.array([(rng.uniform(-5,7),rng.uniform(5.,11),rng.uniform(1.,3.2)) for _ in range(150)]);H=P[:,2]+2.7;drops_obj('POV_CanopyRainDrips',P,H,1/(24*np.sqrt(2*H/9.8)*1.2),.0035*rng.uniform(.6,1.5,150),0.)
def pool_mat():
    def f(N):
        po=N.n('ShaderNodeNewGeometry').outputs['Position'];s=N.n('ShaderNodeSeparateXYZ',{0:po});h=None
        d=N.n('ShaderNodeVectorMath',{0:po,1:(IMP[0][0],IMP[0][1],POOLZ)},operation='DISTANCE').outputs['Value'];foam=N.noise(N.n('ShaderNodeVectorMath',{0:po,1:N.n('ShaderNodeCombineXYZ',{1:N.time(.03)}).outputs[0]},operation='ADD').outputs[0],3.4,8,.7,N.time(.03));fo=N.m('MULTIPLY',N.rng(foam,.47,.66),N.rng(d,.8,5.2,1.,0.))
        rp=N.m('MULTIPLY',N.m('SINE',N.m('SUBTRACT',N.m('MULTIPLY',d,7.),N.time(.55))),N.rng(d,1.,11.,.55,.06));n1=N.noise(N.n('ShaderNodeVectorMath',{0:po,1:N.n('ShaderNodeCombineXYZ',{1:N.time(.026)}).outputs[0]},operation='ADD').outputs[0],3.2,5,.6,N.time(.035))
        bp=N.n('ShaderNodeBump',{'Strength':.55,'Distance':.05,'Height':N.m('ADD',n1,N.m('MULTIPLY',rp,.22))}).outputs[0];b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':N.mix(fo,col(.004,.016,.024),col(.45,.62,.74)),'Roughness':N.rng(fo,0,1,.035,.7),'IOR':1.33,'Normal':bp,'Emission Color':col(.05,.22,.42),'Emission Strength':N.m('MULTIPLY',fo,.09)});return b.outputs[0]
    return mat('POV_Pool',f,.8)
gx,gy=np.meshgrid(np.linspace(-11,11,260),np.linspace(-11,18.5,340),indexing='ij');o,_=grid_obj(np.stack([gx,gy,0*gx+POOLZ],-1),'POV_PoolSurface',C_water,pool_mat())
g,N,gi,go=gtree('POV_PoolWaves');p=N.n('GeometryNodeInputPosition').outputs[0];sx=N.n('ShaderNodeSeparateXYZ',{0:nvec(N,vm(N,'ADD',p,N.n('ShaderNodeCombineXYZ',{1:tm(N,.022)}).outputs[0]),.9,tm(N,.045))}).outputs[2];sp=N.n('GeometryNodeSetPosition',{'Geometry':gi.outputs[0],'Offset':N.n('ShaderNodeCombineXYZ',{2:N.m('MULTIPLY',sx,.16)}).outputs[0]});g.links.new(sp.outputs[0],go.inputs[0]);o.modifiers.new('Waves','NODES').node_group=g
# ---------------------------------------------------------------- alien glow
def light(n,ty,p,to,e,c,size=1.):
    L=bpy.data.lights.new(n,ty);L.energy=e;L.color=c
    if ty=='AREA':L.size=size
    elif ty=='SUN':L.angle=size
    else:L.shadow_soft_size=size
    o=bpy.data.objects.new(n,L);C_l.objects.link(o);o.location=p
    if to is not None:o.rotation_euler=(Vector(to)-Vector(p)).to_track_quat('-Z','Y').to_euler()
    return o
hm=bpy.data.materials.new('POV_BloomHalo');hm.use_nodes=True;hm.node_tree.nodes.clear();N=NT(hm.node_tree);ge=N.n('ShaderNodeNewGeometry');dt=N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeTexCoord').outputs['Object']},operation='NORMALIZE').outputs[0],1:ge.outputs['Incoming']},operation='DOT_PRODUCT').outputs['Value']
e_=N.n('ShaderNodeEmission',{0:col(.02,.30,.85),1:N.m('MULTIPLY',N.m('POWER',N.m('MAXIMUM',dt,0.),6.),.060)});ad=N.n('ShaderNodeAddShader',{0:e_.outputs[0],1:N.n('ShaderNodeBsdfTransparent').outputs[0]});hm.node_tree.links.new(ad.outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0])
_hb=MB();_hb.grids(jlib._ball(17),np.zeros((17,17,2)));HB=_hb.mesh('POV_HaloShell',[hm]);gz=lambda x,y:float(hgt(np.array(float(x)),np.array(float(y))))
BLO=[(-2.7,3.9,.36),(-3.5,5.0,.30),(-2.9,5.5,.24),(-4.3,6.0,.34),(3.1,5.5,.30),(4.4,5.6,.34),(4.0,6.5,.26),(-3.9,9.9,.36),(5.4,8.2,.38),(-1.9,2.7,.24),(2.2,3.3,.22),(-5.8,7.4,.32),(6.6,5.2,.30),(3.6,11.4,.34),(-3.0,12.9,.32),(.9,2.9,.20),(-.9,4.7,.0)]
bs=[]
for k,(x,y,h) in enumerate(BLO):
    if h==0:continue
    z=max(gz(x,y),POOLZ)+h*1.55;bs.append((x,y,z,h))
for k in range(13):      # wall / branch blooms
    i=rng.integers(120,780);j=rng.integers(150,360);p=w[i,j]+nw[i,j]*.35
    if nofall(p[None])[0] and p[1]>4:bs.append((*p,rng.uniform(.28,.45)))
for x,y,z,h in[(-1.5,3.05,2.0,.20),(1.9,3.3,2.25,.19),(3.3,2.75,1.15,.17),(-3.0,3.3,2.3,.22),(-2.7,8.0,3.4,.34),(5.0,7.9,2.9,.34)]:bs.append((x,y,z,h))
for p,h in NEARB:bs.append((*p,h))
for k,(x,y,z,h) in enumerate(bs):
    put('Bloom',C_glow,(x,y,z),eul_up((rng.normal(0,.15),rng.normal(0,.15),1),rng.uniform(0,6.28)),h);hh=obj(HB,C_glow,'POV_BloomHalo_%02d'%k,Matrix.Translation((x,y,z+h*.5))@Matrix.Scale(h*2.0,4));hh.display_type='WIRE'
    for a in('visible_diffuse','visible_glossy','visible_transmission','visible_shadow'):setattr(hh,a,False)
    l=light('POV_Bloom_%02d'%k,'POINT',(x,y-.0,z+h*.95),None,9*(h/.3)**2*(1. if k<len(bs)-len(NEARB) else 1.8),(.07,.50,1.),h*.3);dr=l.data.driver_add('energy').driver;dr.expression='%.3f*(1+.05*sin(frame*%.3f+%.2f))'%(l.data.energy,rng.uniform(.10,.2),rng.uniform(0,6))
for k in range(150):     # carpets of small buds on banks
    x,y=rng.uniform(-8,8),rng.uniform(2.5,13);z=gz(x,y)
    if z>POOLZ+.12:put('Bloom',C_glow,(x,y,z+.12),eul_up((rng.normal(0,.2),rng.normal(0,.2),1),rng.uniform(0,6.28)),rng.uniform(.06,.13))
def gfly():
    g,N,gi,go=gtree('POV_DriftingMotes',[('Assets','NodeSocketCollection',None),('Range','NodeSocketFloat',.6),('Speed','NodeSocketFloat',.02)]);at=lambda n,t:next(o for o in N.n('GeometryNodeInputNamedAttribute',{'Name':n},data_type=t).outputs if o.enabled);p=N.n('GeometryNodeInputPosition').outputs[0];T=N.n('GeometryNodeInputSceneTime').outputs['Frame']
    off=vs(N,nvec(N,p,2.3,N.m('MULTIPLY',T,gi.outputs['Speed'])),N.m('MULTIPLY',gi.outputs['Range'],2.));sp=N.n('GeometryNodeSetPosition',{'Geometry':N.n('GeometryNodeMeshToPoints',{0:gi.outputs[0]}).outputs[0],'Offset':vm(N,'ADD',off,N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',T,.0016),2:N.m('MULTIPLY',T,-.0006)}).outputs[0])})
    ci=N.n('GeometryNodeCollectionInfo',{'Collection':gi.outputs['Assets'],'Separate Children':True,'Reset Children':True});rt=N.n('FunctionNodeEulerToRotation',{0:vm(N,'ADD',at('rot','FLOAT_VECTOR'),vs(N,nvec(N,p,3.,N.m('MULTIPLY',T,.03)),2.2))}).outputs[0]
    i=N.n('GeometryNodeInstanceOnPoints',{'Points':sp.outputs[0],'Instance':ci.outputs[0],'Pick Instance':True,'Instance Index':at('idx','INT'),'Rotation':rt,'Scale':at('scl','FLOAT')});g.links.new(i.outputs[0],go.inputs[0]);return g
G_M=gfly();c=coll('SRC_Mote',SRC);KIND['Mote']=(c,1)
mm=bpy.data.materials.new('POV_Mote');mm.use_nodes=True;mm.node_tree.nodes.clear();N=NT(mm.node_tree);mm.node_tree.links.new(N.n('ShaderNodeEmission',{0:col(.05,.55,1.),1:7.}).outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0]);mb=MB();mb.grids(BALL*1.,np.zeros((5,5,2)));obj(mb.mesh('SRC_MoteBall',[mm]),c)
flush({'Bloom':.10});PTS.clear()
def motes(kind,P,s,R,S):
    me=bpy.data.meshes.new('POV_%s_pts'%kind);me.vertices.add(len(P));me.vertices.foreach_set('co',np.asarray(P,np.float32).ravel())
    for nm,ty,k,v in(('rot','FLOAT_VECTOR','vector',rng.uniform(-.5,.5,(len(P),3))),('scl','FLOAT','value',s),('idx','INT','value',rng.integers(0,KIND[kind][1],len(P)))):me.attributes.new(nm,ty,'POINT').data.foreach_set(k,np.asarray(v,np.int32 if ty=='INT' else np.float32).ravel())
    o=obj(me,C_air,'POV_Drift_'+kind);md=o.modifiers.new('Drift','NODES');md.node_group=G_M;setin(md,Assets=KIND[kind][0],Range=R,Speed=S)
def away(P,d):return P[np.array([min(np.linalg.norm(p-f[0]) for t in SH for f in SH[t][2]) for p in P])>d]
P=away(np.stack([rng.uniform(-8,9,150),rng.uniform(2.5,14,150),rng.uniform(-2.4,2.,150)],-1),1.4);motes('Mote',P,.0055*rng.lognormal(0,.4,len(P)).clip(.5,2.2),.55,.022)
P=away(np.stack([rng.uniform(-5,7.5,70),rng.uniform(-.5,9,70),rng.uniform(-1.6,2.2,70)],-1),.9);motes('Spore',P,rng.uniform(.022,.042,len(P)),.7,.016)
# ---------------------------------------------------------------- near layers around each path (rush past frame edges, sight line kept open)
CL=(975,535,250,215)            # px ellipse that must stay open: crosshair + muzzle
hero=[AST['AST_HeroLeaf_%d'%i] for i in range(6)];PLM=[AST['AST_PalmPlant_%d'%i] for i in range(3)];FRN=[AST['AST_FernPlant_%d'%i] for i in range(4)];MSS=[AST['AST_HangingMoss_%d'%i] for i in range(5)]
def near_leaf_mat():
    """broad leaf: midrib, laterals, reticulate veins, uneven age, chewed holes, patchy water film with real bead relief"""
    def f(N):
        uv=N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0];sp=N.n('ShaderNodeSeparateXYZ',{0:uv});x,y=sp.outputs[0],sp.outputs[1];a=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('MULTIPLY',x,2.),1.));oi=N.n('ShaderNodeObjectInfo').outputs['Random'];off=N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',oi,31.),1:N.m('MULTIPLY',oi,57.)}).outputs[0]
        U=lambda sx,sy:N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeVectorMath',{0:uv,1:(sx,sy,1.)},operation='MULTIPLY').outputs[0],1:off},operation='ADD').outputs[0]
        rib=N.rng(N.m('DIVIDE',a,N.m('ADD',.03,N.m('MULTIPLY',N.m('SUBTRACT',1.,y),.05))),.3,1.,1,0);tri=N.m('PINGPONG',N.m('SUBTRACT',N.m('MULTIPLY',y,float(VN)),N.m('MULTIPLY',a,VK)),.5);lat=N.rng(tri,0.,.07,1,0)
        ret=N.rng(N.n('ShaderNodeTexVoronoi',{'Vector':U(26.,64.),'Scale':1.},feature='DISTANCE_TO_EDGE').outputs[0],0.,.10,1,0);n1=N.noise(U(3.,8.),1.,6,.62);n2=N.noise(U(14.,34.),1.,5,.65)
        age=N.m('ADD',N.m('MULTIPLY',N.rng(a,.55,1.),.35),N.m('ADD',N.m('MULTIPLY',N.rng(y,.72,1.),.35),N.m('ADD',N.m('MULTIPLY',N.m('SUBTRACT',n1,.5),1.5),N.rng(oi,.35,1.,-.35,.35,False))))
        c=N.mix(N.rng(n2,.3,.7),col(.018,.045,.011),col(.040,.088,.022));c=N.mix(N.rng(age,.28,.62),c,col(.105,.095,.022));c=N.mix(N.rng(age,.62,.80),c,col(.050,.026,.010));spot=N.rng(N.noise(U(9.,24.),1.,3,.5),.66,.72);c=N.mix(N.m('MULTIPLY',spot,.7),c,col(.022,.014,.007));vv=N.m('MAXIMUM',rib,N.m('MAXIMUM',N.m('MULTIPLY',lat,.75),N.m('MULTIPLY',ret,.22)));c=N.mix(N.m('MULTIPLY',vv,.6),c,col(.120,.150,.055))
        wet=N.rng(N.noise(U(2.4,5.5),1.,4,.6),.47,.58);vb=N.n('ShaderNodeTexVoronoi',{'Vector':U(34.,92.),'Scale':1.,'Randomness':.95});dr=N.m('SUBTRACT',N.m('ADD',.12,N.m('MULTIPLY',N.n('ShaderNodeSeparateColor',{0:vb.outputs['Color']}).outputs[0],.26)),vb.outputs['Distance']);bead=N.m('MULTIPLY',N.m('POWER',N.m('MAXIMUM',N.m('MULTIPLY',dr,3.6),0.),.5),wet);bm=N.rng(bead,.02,.12)
        h=N.m('ADD',N.m('ADD',N.m('MULTIPLY',rib,-1.),N.m('MULTIPLY',lat,-.65)),N.m('ADD',N.m('MULTIPLY',ret,-.20),N.m('MULTIPLY',n2,.18)));b1=N.n('ShaderNodeBump',{'Strength':.7,'Distance':.0016,'Height':h}).outputs[0];b2=N.n('ShaderNodeBump',{'Strength':.9,'Distance':.0022,'Height':bead,'Normal':b1}).outputs[0]
        ro=N.m('ADD',N.mix2(wet,.56,.27),N.m('MULTIPLY',N.m('SUBTRACT',n2,.5),.22));ro=N.mix2(bm,ro,.06);b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':ro,'Specular IOR Level':.45,'Coat Weight':N.m('MULTIPLY',wet,.30),'Coat Roughness':.10,'Normal':b2});t=N.n('ShaderNodeBsdfTranslucent',{'Color':N.mix(.5,c,col(.09,.15,.03)),'Normal':b1});m=N.n('ShaderNodeMixShader',{0:.20,1:b.outputs[0],2:t.outputs[0]}).outputs[0]
        ho=N.n('ShaderNodeTexVoronoi',{'Vector':U(5.,13.),'Scale':1.});hole=N.m('MULTIPLY',N.m('LESS_THAN',N.m('ADD',ho.outputs['Distance'],N.m('MULTIPLY',N.m('SUBTRACT',n2,.5),.16)),.13),N.m('GREATER_THAN',N.n('ShaderNodeSeparateColor',{0:ho.outputs['Color']}).outputs[0],.80));hole=N.m('MULTIPLY',hole,N.m('GREATER_THAN',a,.14));return N.n('ShaderNodeMixShader',{0:hole,1:m,2:N.n('ShaderNodeBsdfTransparent').outputs[0]}).outputs[0]
    return mat('POV_NearLeaf',f)
NT.mix2=lambda N,f,a,b:N.m('ADD',N.m('MULTIPLY',N.m('SUBTRACT',1.,f),a),N.m('MULTIPLY',f,b))
ML=near_leaf_mat()
for h_ in hero:h_.materials[0]=ML
def vco(me):a=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',a);return a.reshape(-1,3)[::9]
VC={m.name:vco(m) for m in hero}
DRIFT=np.zeros((28,3))
def forbidden(tag,P):
    """True if any point enters, on any frame, the rifle block, the hand/cable strip or the sight ellipse (raw, unmirrored px)"""
    P0=P
    for i_,f in enumerate(SH[tag][2]):
        P=P0+DRIFT[i_];x,y,d=proj(f,P)
        if np.linalg.norm(P-f[0],axis=1).min()<.20:return True
        with np.errstate(invalid='ignore'):
            if ((d>.02)&(d<.75)&(x>-40)&(x<1960)&(y>-40)&(y<1120)).any():return True
            if (((x>940)&(x<1560)&(y>400)&(y<1100))|((x>30)&(x<470)&(y>0)&(y<1080))|(((x-CL[0])/CL[2])**2+((y-CL[1])/CL[3])**2<1)).any():return True
            if tag=='B' and f[0][1]>SH['B'][2][9][0][1] and ((x>560)&(x<1420)&(y>60)&(y<430)).any():return True
    return False
def leaf_at(tag,c,base,y,up,sz,nm):
    y=nz(y);x=nz(np.cross(y,up));z=np.cross(x,y);m=np.eye(4);m[:3,0]=x*sz*1.15;m[:3,1]=y*sz;m[:3,2]=z*sz;m[:3,3]=base+y*sz*.16;k=int(rng.integers(6));P=VC[hero[k].name]@m[:3,:3].T+m[:3,3]
    if forbidden(tag,P):return 0
    wind(obj(hero[k],c,nm,Matrix(m.tolist())),Bend=.10,Tremble=.018,Freq=3.,Reach=1.);return 1
def bough(tag,c,P,r0,shoots,seed):
    r=np.random.default_rng(seed);P=np.array(P)
    q=limb(P,r0,r0*.35,'NEAR_%s_Bough%d'%(tag,seed),c,n=150,nr=30,seed=seed,wob=.35,bump=.38,epi=110);n=0;T=nz(np.gradient(q,axis=0))
    for k in range(shoots):
        j=min(148,int(np.linspace(40,146,shoots)[k]+r.integers(-3,4)));o=q[j];d=nz(np.array([r.normal(0,.5),r.normal(0,.5),-.55])+T[j]*.5);L=r.uniform(.22,.46);t=np.linspace(0,1,16)[:,None];tw=o+d*L*t+np.array([0,0,-1.])*(L*.45)*t**2
        if forbidden(tag,tw):continue
        org=tw[0].copy();mb=MB();tube(mb,tw-org,np.linspace(.0055,.0018,16),8,0,bump=.2,seed=k);obj(mb.mesh('NEAR_%s_Shoot'%tag,[bark]),c,None,Matrix.Translation(org))
        for w_,h in enumerate(range(3,16,2)):
            tt=nz(tw[min(h+1,15)]-tw[h-1]);sd=nz(np.cross(tt,[r.normal(0,.3),r.normal(0,.3),1.]))*(1 if w_%2 else -1);n+=leaf_at(tag,c,tw[h],sd*.85+tt*.6+np.array([0,0,-.35])+r.normal(0,.12,3),np.array([r.normal(0,.25),-.35+r.normal(0,.2),1.]),r.uniform(.13,.25)*(1.1-.035*h),'NEAR_%s_Leaf'%tag)
    print('BOUGH',tag,seed,'lift ok, leaves',n)
for tag,c in(('A',NA),('B',NB)):
    for k,(P,DRIFT) in enumerate(BPLAN[tag]):
        n0=set(c.objects);bough(tag,c,P,(.026,.020,.032,.022)[k%4],16,400+20*(tag=='B')+k)
        em=bpy.data.objects.new('NEAR_%s_Anchor%d'%(tag,k),None);em.empty_display_size=.1;c.objects.link(em);v_=DRIFT[1]-DRIFT[0]
        for i_ in range(-2,31):em.location=DRIFT[0]+v_*i_;em.keyframe_insert('location',frame=SH0[tag]+i_)
        for o in set(c.objects)-n0-{em}:o.parent=em
for c,a,b in((NA,60,110),(NB,250,300)):
    for o in c.objects:
        for f,h in((1,True),(a,False),(b,True)):o.hide_render=h;o.keyframe_insert('hide_render',frame=f)
# ---------------------------------------------------------------- mist, dome, light
dome=obj(AST['SkyMist_Dome'],C_air,'POV_SkyMist_Dome')
def vis(o):
    for a in('visible_diffuse','visible_glossy','visible_transmission','visible_volume_scatter','visible_shadow'):setattr(o,a,False)
vis(dome)
def mist(name,lo,hi,dens,sc_,thr):
    m=bpy.data.materials.new('MAT_'+name);m.use_nodes=True;m.node_tree.nodes.clear();N=NT(m.node_tree);tc=N.n('ShaderNodeTexCoord').outputs['Object'];po=N.n('ShaderNodeNewGeometry').outputs['Position'];mp=N.n('ShaderNodeMapping',{'Vector':po,'Scale':(sc_,sc_*.7,sc_*1.6)});mp.inputs['Location'].driver_add('default_value',0).driver.expression='frame*%.5f'%(sc_*.013);n=N.noise(mp.outputs[0],1.,4,.55,N.time(.012));s=N.n('ShaderNodeSeparateXYZ',{0:tc});e=[N.rng(N.m('ABSOLUTE',s.outputs[k]),.4,1.,1,0) for k in(0,1,2)];de=N.m('MULTIPLY',N.m('MULTIPLY',N.rng(n,thr,thr+.24),N.m('MULTIPLY',N.m('MULTIPLY',e[0],e[1]),e[2])),dens);g=N.n('ShaderNodeGroup',node_tree=FOGG);em=N.n('ShaderNodeEmission',{0:g.outputs['FogColor'],1:N.m('MULTIPLY',de,1.5)});ab=N.n('ShaderNodeVolumeAbsorption',{0:col(0,0,0),1:de});ad=N.n('ShaderNodeAddShader',{0:em.outputs[0],1:ab.outputs[0]});m.node_tree.links.new(ad.outputs[0],N.n('ShaderNodeOutputMaterial').inputs['Volume'])
    x=np.linspace(-1,1,2);X,Y=np.meshgrid(x,x,indexing='ij');O=np.ones_like(X);F=[]
    for ax in range(3):
        for sg in(1,-1):q=[None]*3;q[ax]=O*sg;q[(ax+1)%3]=X;q[(ax+2)%3]=-Y*sg;F.append(np.stack(q,-1))
    mb=MB();mb.grids(np.array(F),np.zeros((2,2,2)));lo,hi=np.array(lo,float),np.array(hi,float);o=obj(mb.mesh(name,[m],False),C_air,None,Matrix.Translation((lo+hi)/2)@Matrix.Diagonal(tuple((hi-lo)/2)+(1,)));o.display_type='WIRE';vis(o)
B_=(.52,.78,1.)
MOONL=light('POV_Moon_Key','SUN',tuple(np.array([0,4,0])-MOON*22),(0,4,0),11.,(.62,.82,1.),.012);light('POV_SkyFill','SUN',(-6,-10,16),(0,8,0),.22,(.34,.62,1.),1.2)
light('POV_FallGlow','AREA',(-.4,11.6,3.6),(0,3,-2.4),300,(.30,.66,1.),3.2);light('POV_WallBounce_R','AREA',(1.8,7.2,3.4),(7.5,8.2,-.4),420,(.42,.72,1.),2.6);light('POV_CanopyRim_L','AREA',(-3.4,5.4,3.6),(-1.4,.6,-.4),150,B_,1.);light('POV_CanopyRim_R','AREA',(5.4,6.4,3.4),(2.6,1.2,-.6),165,B_,1.)
wd=sc.world;bg=[n for n in wd.node_tree.nodes if n.type=='BACKGROUND'][0];bg.inputs[0].default_value=(.030,.085,.160,1);bg.inputs[1].default_value=.38
# ---------------------------------------------------------------- layers + output
LX=nz(np.cross(MOON,[0,1.,0]));LY=np.cross(LX,MOON);RES,HALF,LC=420,11.,np.array([0.,5.,0.])
def shadowmap(zcut=1.7):
    """light-space rasterisation of every canopy polygon above zcut (all instances) -> 1 open / 0 blocked"""
    vl=sc.view_layers[0]
    for l in vl.layer_collection.children:l.exclude=l.name in{'POV_NEAR','POV_SOURCE_ASSETS'}
    vl.update();dg=bpy.context.evaluated_depsgraph_get();cov=np.zeros((RES,RES),bool);cache={};B=np.stack([LX,LY],1)
    W4=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[.25]*4,[.5,.5,0,0],[0,.5,.5,0],[0,0,.5,.5],[.5,0,0,.5]])
    for it in dg.object_instances:
        o=it.object
        if o.type!='MESH' or o.name.startswith(('POV_Bloom','POV_Fall','SRC_Water','POV_Sky','POV_Mist','SRC_Mote','SRC_Alien','SRC_Spore','POV_Canyon','POV_Ground','POV_Pool','POV_Boulder')):continue
        mw=np.array(it.matrix_world)
        if mw[2,3]<-.5 and not o.name.startswith('POV_'):continue
        me=o.data
        if not len(me.polygons):continue
        pc=((mw[:3,3]-LC)@B)
        if it.is_instance and (np.abs(pc)>HALF+1).any():continue
        if me.name not in cache:
            v=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',v);f=np.empty(len(me.loops),np.int32);me.loops.foreach_get('vertex_index',f);q=v.reshape(-1,3)[f.reshape(-1,4)];ed=np.median(np.linalg.norm(q[:,0]-q[:,2],axis=1));cache[me.name]=np.einsum('sk,fkc->fsc',W4,q).reshape(-1,3) if ed>.05 else q.mean(1)[::max(1,int((.012/max(ed,1e-4))**2))]
        p=cache[me.name]@mw[:3,:3].T+mw[:3,3];p=p[p[:,2]>zcut]
        if not len(p):continue
        c=(((p-LC)@B)/(2*HALF)+.5)*RES;c=c[((c>=0)&(c<RES)).all(1)].astype(int);cov[c[:,1],c[:,0]]=True
    return 1.-cov.astype(np.float32)
t1=time.time();SM=shadowmap();print('shadow map %.1fs  open %.2f'%(time.time()-t1,SM.mean()));np.save(os.path.join(ck,'moon_openings.npy'),SM)
def blur(a,s_):
    k=np.exp(-.5*(np.arange(-3*s_,3*s_+1)/s_)**2);k/=k.sum();a=np.apply_along_axis(lambda v:np.convolve(v,k,'same'),0,a);return np.apply_along_axis(lambda v:np.convolve(v,k,'same'),1,a)
def roofproxy(z=6.9):
    ij=np.argwhere(SM<.5);mb=MB();a=lambda k:k/RES*2*HALF-HALF;q=[]
    for dy,dx in((0,0),(0,1),(1,1),(1,0)):
        o=LC+a(ij[:,1]+dx)[:,None]*LX+a(ij[:,0]+dy)[:,None]*LY;q.append(o+MOON*((z-o[:,2])/MOON[2])[:,None])
    V=np.stack(q,1);mb.add(V,np.arange(len(V)*4).reshape(-1,4),np.zeros((len(V)*4,2)));o=obj(mb.mesh('NEAR_RoofShadowCaster',[bark],False),NEAR);o.display_type='WIRE'
    for k in('visible_camera','visible_diffuse','visible_glossy','visible_transmission','visible_volume_scatter'):setattr(o,k,False)
roofproxy()
SB=np.clip(blur(SM,1)*.65+blur(SM,3)*.35,0,1)
im_=bpy.data.images.new('POV_MoonShafts',RES,RES,float_buffer=True,is_data=True);im_.pixels.foreach_set(np.repeat(SB[...,None],4,-1).astype(np.float32).ravel());im_.update();im_.pack()
def bigmist():
    m=bpy.data.materials.new('MAT_POV_Mist');m.use_nodes=True;m.node_tree.nodes.clear();N=NT(m.node_tree);po=N.n('ShaderNodeNewGeometry').outputs['Position'];sp=N.n('ShaderNodeSeparateXYZ',{0:po});X,Y,Z=sp.outputs
    mv=N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeVectorMath',{0:po,1:(.36,.27,.62)},operation='MULTIPLY').outputs[0],1:N.n('ShaderNodeCombineXYZ',{0:N.time(.0045),1:N.time(.002),2:N.time(-.0015)}).outputs[0]},operation='ADD').outputs[0];n=N.noise(mv,1.,3,.55,N.time(.012))
    d=N.n('ShaderNodeVectorMath',{0:N.n('ShaderNodeVectorMath',{0:po,1:(IMP[0][0],IMP[0][1],POOLZ+.4)},operation='SUBTRACT').outputs[0],1:(1.,.8,1.25)},operation='MULTIPLY').outputs[0];d=N.n('ShaderNodeVectorMath',{0:d},operation='LENGTH').outputs['Value']
    low=N.m('MULTIPLY',N.m('MULTIPLY',N.rng(Z,-2.6,.9,1.,0.),N.rng(Y,3.,8.,.12,1.)),N.rng(n,.40,.66));pool=N.m('MULTIPLY',low,.055);base=N.m('MULTIPLY',N.m('MULTIPLY',N.rng(d,.3,4.6,1.,0.),N.rng(n,.28,.6,.25,1.)),.30);de=N.m('ADD',pool,base)
    rel=N.n('ShaderNodeVectorMath',{0:po,1:tuple(LC)},operation='SUBTRACT').outputs[0];U=N.m('ADD',N.m('MULTIPLY',N.n('ShaderNodeVectorMath',{0:rel,1:tuple(LX)},operation='DOT_PRODUCT').outputs['Value'],.5/HALF),.5);V=N.m('ADD',N.m('MULTIPLY',N.n('ShaderNodeVectorMath',{0:rel,1:tuple(LY)},operation='DOT_PRODUCT').outputs['Value'],.5/HALF),.5)
    sh=N.n('ShaderNodeTexImage',{0:N.n('ShaderNodeCombineXYZ',{0:U,1:V}).outputs[0]},image=im_,extension='CLIP').outputs[0];env=N.m('MULTIPLY',N.rng(Z,2.2,3.6,1.,0.),N.rng(N.n('ShaderNodeCameraData').outputs['View Distance'],.25,1.6,0.,1.));sh=N.m('MULTIPLY',N.m('MULTIPLY',sh,env),N.rng(n,.30,.68,.30,1.25))
    g=N.n('ShaderNodeGroup',node_tree=FOGG);e1=N.n('ShaderNodeEmission',{0:g.outputs['FogColor'],1:N.m('MULTIPLY',de,1.5)});e2=N.n('ShaderNodeEmission',{0:col(.30,.62,1.),1:N.m('MULTIPLY',sh,SHAFT)});ab=N.n('ShaderNodeVolumeAbsorption',{0:col(0,0,0),1:de});a1=N.n('ShaderNodeAddShader',{0:e1.outputs[0],1:e2.outputs[0]});a2=N.n('ShaderNodeAddShader',{0:a1.outputs[0],1:ab.outputs[0]});m.node_tree.links.new(a2.outputs[0],N.n('ShaderNodeOutputMaterial').inputs['Volume']);return m
SHAFT=.020;mist('POV_Mist_Volume',(-10,-4.5,-3.3),(10,17.3,3.7),.3,.4,.4);bpy.data.objects['POV_Mist_Volume'].data.materials[0]=bigmist()
v0=sc.view_layers[0];v0.name='POV_BG';v1=sc.view_layers.new('POV_NEAR')
for v,drop,ind in((v0,{'POV_SOURCE_ASSETS','POV_NEAR'},''),(v1,{'POV_SOURCE_ASSETS','POV_SET'},'')):
    v.use=True;v.use_pass_z=True
    for l in v.layer_collection.children:l.exclude=l.name in drop;l.indirect_only=l.name==ind
r=sc.render;r.engine='CYCLES';r.resolution_x,r.resolution_y,r.resolution_percentage=1920,1080,100;r.fps=24;r.film_transparent=True;r.use_persistent_data=True;r.use_motion_blur=True;r.motion_blur_shutter=.5;r.use_border=False;r.use_simplify=False;r.use_compositing=False;r.use_sequencer=False;sc.use_nodes=False if hasattr(sc,'use_nodes') else False
sc.frame_start,sc.frame_end=73,288;cy=sc.cycles;cy.samples=128;cy.use_adaptive_sampling=True;cy.adaptive_threshold=.015;cy.use_denoising=True;cy.denoiser='OPENIMAGEDENOISE';cy.denoising_use_gpu=True;cy.max_bounces=6;cy.diffuse_bounces=2;cy.glossy_bounces=3;cy.transmission_bounces=4;cy.transparent_max_bounces=48;cy.volume_bounces=0;cy.sample_clamp_indirect=2.;cy.sample_clamp_direct=20.;cy.caustics_reflective=cy.caustics_refractive=False;cy.use_animated_seed=True;cy.device='CPU';cy.volume_biased=True;cy.volume_step_rate=1.;cy.volume_max_steps=96
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=0
r.filepath='//renders/pov_####';sc.camera=SH['A'][0];sc.frame_set(95)
def validate():
    bad=[]
    for f in(73,95,100,261,283,288):
        sc.frame_set(f);dg=bpy.context.evaluated_depsgraph_get();seen=set()
        for it in dg.object_instances:
            if not np.isfinite(np.array(it.matrix_world)).all():bad.append((f,it.object.name,'matrix'))
            me=it.object.data if it.object.type=='MESH' else None
            if me is None or me.name in seen:continue
            seen.add(me.name);v=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',v)
            if not np.isfinite(v).all():bad.append((f,it.object.name,'verts'))
    print('VALIDATE non-finite:',bad[:8] or 'none');assert not bad
validate()
sc.camera=SH['A'][0];sc.frame_set(95);bpy.data.orphans_purge(do_local_ids=True,do_linked_ids=True,do_recursive=True)
print('LINKED LIBS',[l.filepath for l in bpy.data.libraries],'IMAGES',[(i.name,bool(i.packed_file)) for i in bpy.data.images if i.source=='FILE'])
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT,'POV.blend'),compress=True);print('DONE',time.time()-T0,'objects',len(bpy.data.objects),'faces',sum(len(m.polygons) for m in bpy.data.meshes))

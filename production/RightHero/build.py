"""base.blend -> RightHero.blend. Replaces the three FG_Frond meshes; camera, rig, particles, liana and lights stay."""
import sys;sys.path.insert(0,'E:/GreenScreen_3D/RightHero/deps_none');sys.path.insert(0,'E:/GreenScreen_3D/RightHero')
import bpy,numpy as np
from mathutils import Vector
from geom import *
s=bpy.context.scene;rig=bpy.data.objects['RIG_FG_Right']
for n in ('FG_Frond_Main','FG_Frond_Lower','FG_Frond_Back'):bpy.data.objects.remove(bpy.data.objects[n])
C=bpy.data.collections['FG_C_RightFrond'];rng=np.random.default_rng(77)
def curve(o,path,vals,idx=0):
    o.animation_data_create()
    ad=o.animation_data
    if not ad.action:ad.action=bpy.data.actions.new(o.name)
    fc=ad.action.fcurve_ensure_for_datablock(o,path,index=idx);fc.keyframe_points.clear();fc.keyframe_points.add(N)
    co=np.empty(2*N,'f');co[::2]=T+1;co[1::2]=vals;fc.keyframe_points.foreach_set('co',co);fc.keyframe_points.foreach_set('interpolation',np.ones(N,dtype='i4'));fc.update()
root=bpy.data.objects.new('RIG_RightPlant',None);C.objects.link(root);root.parent=rig
for k in range(3):curve(root,'location',(OFF-RIG)[:,k],k)
class G:
    def __init__(s,name):
        s.m=bpy.data.materials.new(name);s.m.use_nodes=True;s.t=s.m.node_tree;s.t.nodes.clear()
    def put(s,sock,v):
        if isinstance(v,bpy.types.NodeSocket):s.t.links.new(v,sock)
        else:sock.default_value=v
    def n(s,k,inp={},**kw):
        x=s.t.nodes.new('ShaderNode'+k)
        for a,b in kw.items():setattr(x,a,b)
        for i,v in inp.items():s.put(x.inputs[i],v)
        return x
    def o(s,op,a,b=0.,c=0.):return s.n('Math',{0:a,1:b,2:c},operation=op).outputs[0]
    def mix(s,f,a,b):return s.n('Mix',{0:f,6:a,7:b},data_type='RGBA').outputs[2]
    def sm(s,v,lo,hi,a=0.,b=1.):return s.n('MapRange',{0:v,1:lo,2:hi,3:a,4:b},interpolation_type='SMOOTHSTEP').outputs[0]
def leafmat(k):
    g=G(f'RH leaf {k}');uv=g.n('UVMap',uv_map='UV').outputs[0];ims=[]
    for c in 'AB':
        im=bpy.data.images.load(str(R/f'tex/leaf_{k}_{c}.png'),check_existing=True);im.colorspace_settings.name='Non-Color';im.alpha_mode='CHANNEL_PACKED';ims.append(g.n('TexImage',{0:uv},image=im,extension='EXTEND'))
    A,B=ims;h,vein,dam=g.n('SeparateColor',{0:A.outputs[0]}).outputs;tone,film,mott=g.n('SeparateColor',{0:B.outputs[0]}).outputs
    back=g.n('NewGeometry').outputs['Backfacing']
    col=g.mix(tone,(.0045,.0165,.0075,1),(.013,.036,.0125,1));col=g.mix(g.sm(mott,.45,.85,0,.45),col,(.024,.042,.012,1))
    col=g.mix(g.o('MULTIPLY',vein,.80),col,(.058,.098,.046,1));col=g.mix(g.sm(vein,.86,.99,0,.8),col,(.105,.165,.082,1));col=g.mix(g.o('MULTIPLY',back,.45),col,(.030,.062,.038,1))
    col=g.mix(g.sm(dam,.05,.7,0,.9),col,(.055,.040,.014,1));col=g.mix(g.sm(dam,.62,.95),col,(.016,.010,.005,1))
    bump=g.n('Bump',{'Strength':.60,'Distance':.0018,'Height':h}).outputs[0]
    # Water sheet is smoother than the leaf below it, so highlights break into pools instead of rib lines.
    oc=g.n('TexCoord').outputs['Object'];swell=g.n('TexNoise',{0:oc,'Scale':46.,'Detail':3.5}).outputs[0]
    wet=g.n('Bump',{'Strength':.60,'Distance':.0030,'Height':g.o('ADD',g.o('MULTIPLY',film,.8),g.o('ADD',g.o('MULTIPLY',swell,.9),g.o('MULTIPLY',h,.30)))}).outputs[0]
    p=g.n('BsdfPrincipled',{'Base Color':col,'Roughness':g.o('ADD',g.o('MULTIPLY',film,-.12),g.o('ADD',.50,g.o('MULTIPLY',mott,.10))),'IOR':1.42,'Specular IOR Level':.30,'Normal':bump,'Coat Weight':g.sm(film,.35,.75,.02,.80),'Coat Roughness':g.sm(mott,.2,.9,.07,.26),'Coat IOR':1.33,'Coat Normal':wet})
    tc=g.mix(g.o('MULTIPLY',vein,.7),(.016,.075,.038,1),(.006,.026,.014,1))
    tr=g.n('BsdfTranslucent',{0:tc,1:bump});x=g.n('MixShader',{0:.30,1:p.outputs[0],2:tr.outputs[0]})
    y=g.n('MixShader',{0:A.outputs[1],1:g.n('BsdfTransparent').outputs[0],2:x.outputs[0]});g.n('OutputMaterial',{0:y.outputs[0]});return g.m
LM=[leafmat(k) for k in range(4)]
g=G('RH water');g.n('OutputMaterial',{0:g.n('BsdfPrincipled',{'Base Color':(.93,.98,1,1),'Roughness':.02,'IOR':1.333,'Transmission Weight':.94}).outputs[0]});WATER=g.m
g=G('RH stem');oc=g.n('TexCoord').outputs['Object'];n1=g.n('TexNoise',{0:oc,'Scale':60.,'Detail':5.}).outputs[0]
g.n('OutputMaterial',{0:g.n('BsdfPrincipled',{'Base Color':g.mix(g.sm(n1,.4,.65),(.014,.036,.016,1),(.026,.056,.026,1)),'Roughness':.42,'Coat Weight':.5,'Coat Roughness':.15,'Normal':g.n('Bump',{'Strength':.5,'Distance':.0015,'Height':n1}).outputs[0]}).outputs[0]});STEM=g.m
def sphere(nu,nv):
    th=np.linspace(.02,np.pi-.02,nu);ph=np.arange(nv)/nv*2*np.pi
    v=np.stack([np.outer(np.sin(th),np.cos(ph)),np.outer(np.sin(th),np.sin(ph)),np.outer(np.cos(th),np.ones(nv))],-1).reshape(-1,3)
    return v,np.array([(i*nv+j,(i+1)*nv+j,(i+1)*nv+(j+1)%nv,i*nv+(j+1)%nv) for i in range(nu-1) for j in range(nv)])
SV,SF=sphere(10,16)
def mesh(name,v,f,mats,uv=None,mi=None):
    me=bpy.data.meshes.new(name);me.from_pydata(np.asarray(v).tolist(),[],np.asarray(f).tolist())
    for k in mats:me.materials.append(k)
    if uv is not None:
        li=np.empty(len(me.loops),'i');me.loops.foreach_get('vertex_index',li);me.uv_layers.new(name='UV').data.foreach_set('uv',np.asarray(uv,'f')[li].ravel())
    if mi is not None:me.polygons.foreach_set('material_index',np.asarray(mi,'i'))
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool));me.update();o=bpy.data.objects.new(name,me);C.objects.link(o);o.parent=root;return o
def tube(P,r,nv=14):
    t=nz(np.gradient(P,axis=0));x=nz(np.cross(t,[.2,1,.1]));y=np.cross(t,x);a=np.arange(nv)/nv*2*np.pi
    v=P[:,None]+r[:,None,None]*(np.cos(a)[None,:,None]*x[:,None]+np.sin(a)[None,:,None]*y[:,None]);n=len(P)
    return v.reshape(-1,3),np.array([(i*nv+j,i*nv+(j+1)%nv,(i+1)*nv+(j+1)%nv,(i+1)*nv+j) for i in range(n-1) for j in range(nv)])
drips=[];MODE=dict(lift=(.1,0,0),side=(0,.1,0),roll=(0,0,.3))
for l in LEAVES:
    nu,nv,u,v=l.grid();a=np.arange((nu-1)*(nv-1));k=a//(nv-1)*nv+a%(nv-1);F=[np.stack([k,k+1,k+nv+1,k+nv],1)];mi=[np.zeros(len(k),'i')]
    nb=l.beads;bu=rng.beta(1.5,1.3,nb)*.86+.07;bv=rng.uniform(-.86,.86,nb);r=.0009+.0032*rng.random(nb)**2.6;el=rng.uniform(.85,1.3,nb)
    q=np.linspace(0,.97,90)
    def shape(m):
        P=l.pos(u,v,m);b,n=l.surf(bu,bv,m);t=nz(np.cross(n,[1.,.1,0]));bt=np.cross(n,t)
        B=b[:,None]+r[:,None,None]*(SV[None,:,:1]*t[:,None]*el[:,None,None]+SV[None,:,1:2]*bt[:,None]+(SV[None,:,2:]*.60+.32)*n[:,None])
        c,nn=l.surf(q,q*0,m);M,_=tube(c-nn*(l.L*(.0088*(1-q)**.75+.0012))[:,None],l.L*(.0070*(1-q)**.75+.0006),10);return np.concatenate([P,B.reshape(-1,3),M])
    rest=shape((0,0,0));base=nu*nv
    for j in range(nb):F.append(SF+base+j*len(SV));mi.append(np.ones(len(SF),'i'))
    _,f=tube(np.zeros((90,3))+np.arange(90)[:,None],np.ones(90),10);F.append(f+base+nb*len(SV));mi.append(np.full(len(f),2))
    uv=np.zeros((len(rest),2));uv[:base]=np.stack([(v+1)/2,u],1)
    o=mesh('RH_'+l.name,rest,np.concatenate(F),[LM[l.tex],WATER,STEM],uv,np.concatenate(mi));o.shape_key_add(name='Rest',from_mix=False);mot=motion(l)
    for z,(nm,m) in enumerate(MODE.items()):
        kb=o.shape_key_add(name=nm,from_mix=False);kb.slider_min,kb.slider_max=-10,10;kb.data.foreach_set('co',shape(m).astype('f').ravel());curve(o.data.shape_keys,f'key_blocks["{nm}"].value',mot[:,z]/max(m))
    v0,f0=tube(l.pet,np.linspace(.0085,.0085*l.L/.40,60)*(1+.10*np.sin(np.linspace(0,9,60))));mesh('RH_pet_'+l.name,v0,f0,[STEM])
    if l.drip:drips.append((l,np.array([[l.pos(np.array([w]),np.array([0.]),m)[0]+[0,0,.0015] for m in [(0,0,0),*MODE.values()]] for w in np.linspace(.45,.995,14)]),mot))
# Live drops: a bead gathers on the midrib, hangs from the tip, necks, lets go (24 fps gravity).
v,f=sphere(17,20);z=v[:,2].copy();k=1-.62*np.maximum(z,0)**1.5;v[:,0]*=k;v[:,1]*=k;v[:,2]=np.where(z>0,z*1.55,z)
for l,K,mot in drips:
    W=mot/[max(m) for m in MODE.values()];path=np.array([p[0]+W@(p[1:]-p[0]) for p in K]);tip=path[-1]
    for j in l.drip:
        o=mesh(f'RH_drop_{l.name}_{j}',v,f,[WATER]);r=.0040;loc=np.tile(tip[j],(N,1)).astype(float);sc=np.zeros((N,3))
        for n in range(max(0,j-70),min(N,j+16)):
            t=n-j
            if t<-34:e=(t+70)/36;w=e*e*12.99;i=int(w);loc[n]=path[i][n]+(path[i+1][n]-path[i][n])*(w-i);q=r*(.35+.2*e)*float(sm((t+70)/8));sc[n]=(q,q,q*.65)
            elif t<=0:e=float(sm((t+34)/33));q=r*(.55+.45*e);st=1+.55*float(sm((t+7)/7));sc[n]=(q*(1.1-.10*st),)*2+(q*st,);loc[n]=tip[n]-[0,0,q*st*1.2]
            else:loc[n]=tip[j]-OFF[n]+OFF[j]-[0,0,r*2]-np.array([0,0,.5*9.81*(t/24)**2]);sc[n]=r
        for q in range(3):curve(o,'location',loc[:,q],q);curve(o,'scale',sc[:,q],q)
# Plant-only light: broad moon sheen from behind plus a faint teal bloom, linked so particles and liana are untouched.
def area(n,at,to,e,col,size):
    d=bpy.data.lights.new(n,'AREA');d.energy=e;d.color=col;d.size=size;d.shape='DISK';o=bpy.data.objects.new(n,d);o.location=at;C.objects.link(o);o.rotation_euler=(Vector(to)-Vector(at)).to_track_quat('-Z','Y').to_euler();o.light_linking.receiver_collection=RC
RC=bpy.data.collections.new('RH_receivers')
for o in C.objects:
    if o.type=='MESH':RC.objects.link(o)
RO=bpy.data.collections.new('RH_everything_else')
for o in s.objects:
    if o.type=='MESH' and o.name not in RC.objects:RO.objects.link(o)
for n in ('LGT_FG_BackRim_R','LGT_Mid_RightEdge'):bpy.data.objects[n].light_linking.receiver_collection=RO
c0=pt(1600,800,1.25)+OFF[199]
area('RH moon sheen',c0+[.35,1.45,.95],c0,2.6,(.42,.72,1.),.55)
area('RH sky',c0+[-.35,-.9,1.1],c0,1.0,(.38,.70,1.),.9)
area('RH bloom teal',c0+[-.35,.55,.22],c0,.55,(.10,1.,.72),.10)
s.camera=bpy.data.objects['CAM_TRACK_360'];s.frame_set(200)
print('INFO',{l.name:round(float(l.L),3) for l in LEAVES},sum(len(o.data.polygons) for o in RC.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(R/'RightHero.blend'),compress=True,copy=True,relative_remap=True)

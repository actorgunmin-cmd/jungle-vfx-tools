"""실사 디테일과 생물 발광. develop.py 다음에 부른다. 발광은 BQG 라벨이 붙은 노드와 BQ_Glow* / *Bloom* 광원으로만 낸다 (층 분리용)."""
import bpy,os,math,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from jlib_src import NT,col,P,nz,MB,BALL,tube,spline,CAMD
import develop as dv
D=bpy.data
TEAL,VIO,LIM=(.03,.80,.72),(.36,.22,1.),(.12,.85,.34)
def gmat(n,core=1.,body=(.05,.09,.09),by='obj'):
    """발광 재질: 청록 위주, 보라·연두 약간. by=obj 면 물체마다, pos 면 자리마다 색이 다르다"""
    m=D.materials.get(n)
    if m:return m
    m=D.materials.new(n);m.use_nodes=True;m.node_tree.nodes.clear();N=NT(m.node_tree);po=N.n('ShaderNodeNewGeometry').outputs['Position'];oi=N.n('ShaderNodeObjectInfo').outputs['Random'];q=N.m('FRACT',N.m('MULTIPLY',oi,41.7)) if by=='obj' else N.rng(N.noise(po,.55,2),.25,.75,0,1,False);uv=N.n('ShaderNodeSeparateXYZ',{0:N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]}).outputs
    c=N.mix(N.rng(q,.78,.81),N.mix(N.rng(q,.70,.73),col(*TEAL),col(*LIM)),col(*VIO));fl=N.rng(N.noise(po,7.,4,.7),.36,.68,.12,1.5) if 'Vein' not in n else N.m('MULTIPLY',N.rng(N.noise(po,16.,4,.7),.44,.66,.0,1.7),N.rng(N.noise(po,1.7,3),.46,.62,.0,1.));lw=N.n('ShaderNodeLayerWeight',{0:.35}).outputs['Facing'];st=N.m('MULTIPLY',fl,N.m('MULTIPLY',N.rng(uv[1],0.,1.,.25,1.) if by=='obj' else 1.,core));st=N.m('MULTIPLY',st,N.rng(lw,0,1,1.25,.55,False));g=N.m('MULTIPLY',st,1.);g.node.label='BQG'
    e=N.n('ShaderNodeEmission',{0:c,1:g});b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':col(*body),'Roughness':.38,'Coat Weight':.35});a=N.n('ShaderNodeAddShader',{0:e.outputs[0],1:b.outputs[0]});m.node_tree.links.new(a.outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0]);return m
_L=[0]
def glight(c,p,w,rgb,r=.06):
    l=D.lights.new('BQ_Glow_%03d'%_L[0],'POINT');_L[0]+=1;l.energy=w;l.color=rgb;l.shadow_soft_size=r;o=D.objects.new(l.name,l);c.objects.link(o);o.location=[float(x) for x in p];return o
# ---------------------------------------------------------------- 메시
def rev(mb,prof,cx,mat,n=22,rip=0.,seed=0,tilt=(0,0)):
    """회전체: prof=(r,z) 배열. uv.y = 위에서 아래로 0..1"""
    r=np.random.default_rng(seed);b=np.linspace(0,2*np.pi,n);p=np.asarray(prof,float);w=1+rip*np.sin(b*5+r.uniform(0,6))*.5+rip*np.sin(b*11+r.uniform(0,6))*.3
    V=np.stack([p[:,:1]*np.cos(b)*w,p[:,:1]*np.sin(b)*w,p[:,1:]+0*b],-1);V[...,2]+=tilt[0]*V[...,0]+tilt[1]*V[...,1];T=np.stack(np.meshgrid(np.linspace(0,1,len(p)),b/6.283,indexing='ij')[::-1],-1);mb.grids((V+np.asarray(cx))[None],T,mat)
def shrooms():
    """버섯 무리 4종: 갓, 주름 밑면, 휜 대"""
    R=[];r=np.random.default_rng(5)
    for k in range(4):
        mb=MB()
        for j in range(int(r.integers(5,12))):
            s=r.uniform(.35,1.)*(1. if k<2 else .7);x,y=r.normal(0,.55,2);h=s*r.uniform(.8,1.9);lean=r.normal(0,.22,2);t=np.linspace(0,1,9)[:,None];path=np.array([x,y,-.1])+np.hstack([lean[0]*t**2*h,lean[1]*t**2*h,t*h]);tube(mb,path,np.linspace(.075,.045,9)*s,9,1)
            R0=.42*s*(1.25 if k%2 else .85);H=.30*s*(.55 if k%2 else 1.2);a=np.linspace(0,1,9);top=np.stack([R0*np.sin(a*1.57),H*np.cos(a*1.57)],-1);un=np.stack([R0*(1-a[1:]*.85),-.05*s+.10*s*a[1:]],-1);rev(mb,np.vstack([top,un]),path[-1]-[0,0,.02],0,24,.10,int(r.integers(999)),lean*.6)
        R.append(mb.mesh('BQ_Shroom%d'%k,[gmat('BQ_ShroomCap',2.1,(.10,.16,.17)),gmat('BQ_ShroomStem',.45,(.09,.12,.12))]))
    return R
def fiddles():
    """말린 고사리 새순: 안쪽으로 점점 밝아지는 선과 짧은 잎"""
    R=[];r=np.random.default_rng(6)
    for k in range(3):
        mb=MB()
        for j in range(int(r.integers(3,6))):
            x,y=r.normal(0,.10,2);h=r.uniform(.35,.8);yaw=r.uniform(0,6.28);tn=r.uniform(1.3,2.2);n=70;t=np.linspace(0,1,n);a=np.maximum(t-.52,0)/.48;rd=.135*h*(1-a)**1.25+.012*h;ang=a*tn*6.283;X=np.where(a>0,rd*np.sin(ang)*1.,0)+.05*h*t**2;Z=h*np.minimum(t/.52,1)*.8+np.where(a>0,.135*h-rd*np.cos(ang),0)
            pth=np.stack([x+X*math.cos(yaw),y+X*math.sin(yaw),Z],-1);tube(mb,pth,np.linspace(.011,.0035,n)*h*1.6,7,0)
            for q in range(34,n-2,1):
                d=nz(pth[q+1]-pth[q-1]);u=np.array([-math.sin(yaw),math.cos(yaw),0]);l=.05*h*(1-.75*a[q])
                for sg in(1,-1):e=pth[q]+u*sg*l*np.linspace(0,1,4)[:,None]+d*.3*l*np.linspace(0,1,4)[:,None]**2;tube(mb,e,np.linspace(.0036,.0010,4)*h*1.5,4,1)
        R.append(mb.mesh('BQ_Fiddle%d'%k,[gmat('BQ_FiddleStem',1.1,(.03,.08,.05)),gmat('BQ_FiddleLeaf',.55,(.03,.09,.05))]))
    return R
def threads(c,pts,seed,name='BQ_GlowThreads'):
    """수관에서 늘어진 빛나는 실 가닥. pts=(x,y,z꼭대기,길이). 가닥마다 물체 하나, 원점 = 매달린 자리 (따로 흔들린다)"""
    r=np.random.default_rng(seed);m=gmat('BQ_Thread',.17,(.03,.06,.06),'pos');b=gmat('BQ_Bead',.95,(.05,.08,.08),'pos')
    for j,(x,y,z,l) in enumerate(pts):
        mb=MB();k=max(1.,np.hypot(x,y+CAMD)/7.);n=16;t=np.linspace(0,1,n)[:,None];sw=r.normal(0,.05,3)*[1,1,0];pth=-np.array([0,0,1.])*l*t+sw*np.sin(t*2.6)+r.normal(0,.004,(n,3));tube(mb,pth,np.linspace(.0011,.0006,n)*k,4,0)
        hub=r.uniform(.15,1,int(r.integers(1,4)));Q=np.clip(np.concatenate([h_+r.normal(0,.035,int(r.integers(2,7))) for h_ in hub]+[r.uniform(.08,1,int(l*r.uniform(1,4)))]),.03,1)
        for q in np.sort(Q):
            i=min(int(q*(n-1)),n-2);w=q*(n-1)-i;o=pth[i]*(1-w)+pth[i+1]*w;s=float(np.exp(r.uniform(np.log(.0006),np.log(.0040))))*k*(1.35 if r.random()<.10 else .8);o=o+r.normal(0,.0022*k,3)*[1,1,0];mb.grids(BALL[:,::2,::2]*s*[1,1,r.uniform(1.1,3.2)]+o,np.zeros((3,3,2)),1)
        o=D.objects.new('%s_%03d'%(name,j),mb.mesh('%s_%03d'%(name,j),[m,b]));c.objects.link(o);o.location=(float(x),float(y),float(z))
def verts(o,view=True,lim=None):
    me=o.data;n=len(me.vertices);v=np.empty(n*3,'f');me.vertices.foreach_get('co',v);k=np.empty(n*3,'f');me.vertex_normals.foreach_get('vector',k);M=np.array(o.matrix_world);v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3];k=nz(k.reshape(-1,3)@M[:3,:3].T);f=nz(np.array([0,-CAMD,0])-v)
    ok=((k*f).sum(-1)>-.15) if view else np.ones(n,bool)
    if lim is not None:ok&=(v[:,2]>lim[0])&(v[:,2]<lim[1])
    return v[ok],k[ok]
def climb(c,o,n,seed,lim,off=.035,w=1.,name='BQ_GlowVein'):
    """줄기를 타고 오르는 발광 맥: 껍질 표면을 따라 갈라지며 올라가고 군데군데 껍질에 묻힌다"""
    v,k=verts(o,True,lim)
    if len(v)<200:return
    kd=KDTree(len(v));[kd.insert(x,i) for i,x in enumerate(v)];kd.balance();r=np.random.default_rng(seed);mb=MB();dist=np.hypot(v[:,0],v[:,1]+CAMD).mean();rad=max(.0019,.00034*dist)*w
    def walk(p,d,l,depth):
        A=[];st=max(.018,.0095*dist);q=p.copy();mo=d.copy()
        for j in range(int(l/st)):
            mo=mo*.90+r.normal(0,.16,3)+[0,0,.03];d=nz(mo);q=q+d*st;NN=kd.find_n(q,6);wq=np.array([1/(x[2]+.01) for x in NN]);wq/=wq.sum();i=NN[0][1];kn=nz((k[[x[1] for x in NN]]*wq[:,None]).sum(0));co=(np.array([x[0] for x in NN])*wq[:,None]).sum(0);q=q-kn*((q-co)@kn);A.append(q+kn*off*(1+.35*math.sin(j*.31+seed)));
            if depth<2 and r.random()<.045:walk(q,nz(d+nz(np.cross(d,k[i]))*r.choice([-1,1])*.9),l*(1-j*st/l)*.55,depth+1)
            if q[2]>lim[1]-.05:break
        if len(A)>4:
            A=spline(np.array(A),len(A)*2);tube(mb,A,np.linspace(rad,rad*.35,len(A))*(1 if depth==0 else .62),5,0)
            for e in A[r.random(len(A))<.10]:s=rad*r.uniform(1.4,2.6);mb.grids(BALL[:,::2,::2]*s+e,np.zeros((3,3,2)),1)
    for j in range(n):i=r.integers(len(v));walk(v[i],np.array([0,0,1.]),r.uniform(1.2,4.)*max(1,dist/9),0)
    if mb.n:ob=D.objects.new(name,mb.mesh(name,[gmat('BQ_Vein',.50,(.03,.06,.05),'pos'),gmat('BQ_Bead',.95,(.05,.08,.08),'pos')]));c.objects.link(ob);return ob
def scatter(c,ME,v,k,n,smin,smax,seed,name,up=.55,lights=0,w=.5,mind=0.):
    r=np.random.default_rng(seed);t=0;Q=[]
    for i in r.permutation(len(v))[:n*30]:
        p=v[i]
        if mind and Q and min(np.linalg.norm(p-q) for q in Q)<mind:continue
        Q.append(p);z=nz(k[i]*(1-up)+np.array([0,0,up]));o=D.objects.new('%s_%03d'%(name,t),ME[int(r.integers(len(ME)))]);c.objects.link(o);o.location=[float(x) for x in p];o.rotation_mode='QUATERNION';o.rotation_quaternion=Vector(z).to_track_quat('Z','Y')@Vector((0,0,1)).rotation_difference(Vector((0,0,1)));o.rotation_quaternion=o.rotation_quaternion@__import__('mathutils').Quaternion((0,0,1),float(r.uniform(0,6.28)));s=float(np.exp(r.uniform(np.log(smin),np.log(smax))));o.scale=(s,)*3
        if lights and t%lights==0:glight(c,p+k[i]*.12+[0,0,.06],w*r.uniform(.5,1.5),TEAL if r.random()<.75 else VIO)
        t+=1
        if t>=n:break
    return Q
# ---------------------------------------------------------------- 고치기
def farmatte(ymin):
    """원경 잎: 젖은 반사를 없애고 어둡게. 흰 잎 조각이 안개에 뜨지 않게"""
    C={};M={}
    for o in bpy.context.scene.objects:
        if o.type!='MESH' or not o.name.startswith(('AST_','BQ_Tree','BQ_Taro','BQ_Big')) or o.matrix_world.translation[1]<ymin:continue
        me=o.data
        if me.name not in C:
            q=me.copy()
            for i,m in enumerate(list(q.materials)):
                if m and m.name.startswith(('MAT_','BQ_Tree')) and 'Bark' not in m.name:
                    if m.name not in M:n=dv.newmat('BQF_'+m.name,m.name);kd='LeafStrap' if ('Fern' in m.name or 'Palm' in m.name) else 'LeafBroad';dv.rebuild(n,dv.leaf((.006,.019,.014),(.016,.044,.028),kd,.26,.78,0.,2.,0.,1.,0.,.06),dv.FOG);M[m.name]=n
                    q.materials[i]=M[m.name]
            C[me.name]=q
        o.data=C[me.name]
    print('BQ far',len(C),flush=True)
def bendleaves():
    """근경 큰 잎: 휘어짐, 가장자리 물결, 끝 처짐 (물방울도 같은 식으로 함께 움직인다)"""
    done=set();n=0
    for o in bpy.context.scene.objects:
        if not o.name.startswith('FG_Leaf') or o.data.name in done:continue
        me=o.data;done.add(me.name);r=np.random.default_rng(len(done)*7);v=np.empty(len(me.vertices)*3,'f');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);x=v[:,0]/.185;y=(v[:,1]+.17)/1.17;y=np.clip(y,0,1.05);ax=np.abs(x);en=np.maximum(np.sin(np.pi*np.clip(y,0,1)),0)**.5
        dz=.034*r.uniform(.5,1.5)*ax**2*en-.10*r.uniform(.4,1.6)*y**2.2+(.014*np.sin(y*r.uniform(17,26)+r.uniform(0,6)+np.sign(x)*r.uniform(.4,1.8))+.007*np.sin(y*r.uniform(38,55)+r.uniform(0,6)*np.sign(x)))*ax**2.2*en+.020*r.uniform(-1,1)*x*np.sin(np.pi*y);v[:,2]+=dz;v[:,0]+=.030*r.uniform(-1,1)*np.sin(y*3.2);assert np.isfinite(v).all(),o.name;me.vertices.foreach_set('co',v.ravel());me.update();n+=1
    print('BQ bend',n,flush=True)
def loosevines():
    """늘어진 잎줄(HangingMoss): 똑같은 간격으로 마주난 잎이 사슬·점선으로 보인다. 잎마다 크기·방향·자리를 흩고 몇 장은 떨어뜨린다"""
    n=0
    for me in {o.data for o in bpy.context.scene.objects if o.type=='MESH' and 'HangingMoss' in o.data.name}:
        N=len(me.vertices);v=np.empty(N*3,'f');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);e=np.empty(len(me.edges)*2,'i');me.edges.foreach_get('vertices',e);e=e.reshape(-1,2);L=np.arange(N)
        while True:
            m=np.minimum(L[e[:,0]],L[e[:,1]]);K=L.copy();np.minimum.at(K,e[:,0],m);np.minimum.at(K,e[:,1],m);K=K[K]
            if (K==L).all():break
            L=K
        u,inv,cnt=np.unique(L,return_inverse=True,return_counts=True);r=np.random.default_rng(len(me.name)*7+N);ht=np.zeros(len(u));lo=np.full(len(u),9e9);hi=-lo;np.minimum.at(lo,inv,v[:,2]);np.maximum.at(hi,inv,v[:,2]);strand=(hi-lo)>.22*np.ptp(v[:,2]);sv=v[strand[inv]]
        if not len(sv):print('BQ vine: 줄기 못 찾음',me.name,len(u),flush=True);continue
        t=KDTree(len(sv));[t.insert(p,i) for i,p in enumerate(sv)];t.balance();od=np.argsort(inv,kind='stable');st=np.concatenate([[0],np.cumsum(cnt)])
        for k in range(len(u)):
            if strand[k]:continue
            q=od[st[k]:st[k+1]];p=v[q];d=np.array([t.find(Vector(x))[2] for x in p[::max(1,len(p)//10)]]);an=p[::max(1,len(p)//10)][d.argmin()]
            sc=.02 if r.random()<.30 else float(np.clip(np.exp(r.normal(.05,.42)),.35,1.9));a=r.normal(0,.75,3);c_,s_=np.cos(a),np.sin(a);R=np.array([[c_[2],-s_[2],0],[s_[2],c_[2],0],[0,0,1]])@np.array([[1,0,0],[0,c_[0],-s_[0]],[0,s_[0],c_[0]]])@np.array([[c_[1],0,s_[1]],[0,1,0],[-s_[1],0,c_[1]]]);v[q]=an+(p-an)@R.T*sc;v[q,2]+=r.normal(0,.35)*np.ptp(p[:,2])
        me.vertices.foreach_set('co',v.ravel());me.update();n+=1;print('BQ vine',me.name,'잎',int((~strand).sum()),'줄기',int(strand.sum()),flush=True)
def shiftclump(dx=.62):
    """배우 머리 바로 뒤에 붙던 검은 덤불 덩어리를 오른쪽으로 옮긴다 (그 자리는 안개 낀 원경이 보인다)"""
    n=0;bpy.context.view_layer.update()
    for o in bpy.context.scene.objects:
        if o.type!='MESH' or o.name.startswith(('Liana','FG_','LV','Waterfall','BG_','BQ_Amber','Trunk')) or not o.data.vertices:continue
        b=np.array([o.matrix_world@Vector(c) for c in o.bound_box]);c=b.mean(0);z=np.ptp(b,0).max()
        if .85<c[0]<2.25 and 2.2<c[1]<3.75 and -1.6<c[2]<.62 and z<1.9:o.matrix_world.translation.x+=dx;n+=1;z>1.0 and print('BQ clump big',o.name,b.min(0).round(2),b.max(0).round(2),flush=True)
    print('BQ clump',n,flush=True)
def cleanbloom(keep=()):
    """튤립+점 방사 꽃은 숨기고(호박색만 남김) 점 방사 부분을 지운다"""
    import bmesh
    for me in {o.data for o in bpy.context.scene.objects if o.type=='MESH' and o.name.startswith('BQ_AmberBloom')}:
        b=bmesh.new();b.from_mesh(me);co=[i for i,m in enumerate(me.materials) if 'Core' in m.name];F=[f for f in b.faces if f.material_index in co];zt=max(f.calc_center_median().z for f in b.faces if f.material_index not in co);F=[f for f in F if f.calc_center_median().z>zt*.62 or f.calc_area()<1e-9];bmesh.ops.delete(b,geom=F,context='FACES');b.to_mesh(me);b.free()
    for o in bpy.context.scene.objects:
        if o.name.startswith(('AlienBloom_','BloomHalo_','SRC_AlienBloom','POV_BloomHalo','SCATTER_Bloom')):o.hide_render=True;o.hide_viewport=True
def epi(c,trunks,n,seed,zl,smin,smax):
    """줄기에 붙은 착생 고사리·넓은 잎·늘어진 이끼"""
    r=np.random.default_rng(seed);F=[dv.mesh('FernPlant_%d'%i) for i in range(4)]+[dv.mesh('BroadClump_%d'%i) for i in range(5)];M=[dv.mesh('HangingMoss_%d'%i) for i in range(5)]
    for o in trunks:
        v,k=verts(o,True,zl)
        if len(v)<100:continue
        d=max(1.,(np.hypot(v[:,0],v[:,1]+CAMD).mean())/9);scatter(c,F,v,k,n,smin*d,smax*d,int(r.integers(9999)),'BQ_Epi',.35);Q=v[r.integers(len(v),size=n//2)]
        for j,p in enumerate(Q):q=D.objects.new('BQ_EpiMoss_%03d'%j,M[int(r.integers(5))]);c.objects.link(q);q.location=[float(x) for x in p];s=r.uniform(.5,1.2)*d;q.scale=(s,s,s*r.uniform(.8,1.7));q.rotation_euler=(0,0,r.uniform(0,6.28))
# ---------------------------------------------------------------- 층 분리
def glowmode(on):
    """on=0 배경(생물 발광 끔) / on=1 생물 발광과 그것이 주변에 주는 빛만 / None 둘 다"""
    if on is None:return
    from collections import Counter;K=Counter()
    isg=lambda o:o.name.startswith(('BQ_Glow','BQ_FungiL')) or 'Bloom' in o.name
    for o in bpy.context.scene.objects:
        if o.type=='LIGHT' and not o.hide_render:o.hide_render=isg(o)!=bool(on);K[o.hide_render]+=1
    trees=[m.node_tree for m in D.materials if m.node_tree]
    for t in trees:
        for n in t.nodes:
            if n.label=='BQG' and not on:n.inputs[1].default_value=0.;K['g']+=1
            if on and n.type=='EMISSION' and not (n.inputs[1].is_linked and n.inputs[1].links[0].from_node.label=='BQG'):
                for l in list(n.inputs[1].links):t.links.remove(l)
                n.inputs[1].default_value=0.;K['e']+=1
            if on and n.type=='BSDF_PRINCIPLED':
                e=n.inputs['Emission Strength']
                for l in list(e.links):t.links.remove(l)
                e.default_value=0.
    if on:
        g=D.node_groups['JUNGLE_FOG']
        for n in g.nodes:
            if n.type=='VECT_MATH' and n.operation=='MULTIPLY' and n.label=='BQTONE':n.inputs[1].default_value=(0,0,0)
            if n.type=='EMISSION' and not any(q.label=='BQTONE' for q in g.nodes):n.inputs[1].default_value=0
        w=bpy.context.scene.world
        if w and w.node_tree:
            for n in w.node_tree.nodes:
                if n.type=='BACKGROUND':
                    for l in list(n.inputs[1].links):w.node_tree.links.remove(l)
                    n.inputs[1].default_value=0.
        for o in bpy.context.scene.objects:
            if 'SkyMist' in o.name:o.hide_render=True
    print('BQ glowmode',on,dict(K),flush=True)
# ---------------------------------------------------------------- 3인칭
def jungle():
    s=bpy.context.scene;C={c.name:c for c in D.collections};g=C['BG_06_AlienGlow'];pl=C['BG_03_CliffPlants'];bpy.context.view_layer.update();r=np.random.default_rng(41);cleanbloom();farmatte(7.2);bendleaves()
    TR=[o for o in s.objects if o.name.startswith('Trunk')];BG=[o for o in TR if 'BQ' in o.name];epi(pl,BG,26,3,(-3.5,4.5),.35,.95);epi(pl,[o for o in TR if o not in BG],14,4,(-3,3),.3,.7)
    for i,o in enumerate(TR):climb(g,o,7 if 'BQ' in o.name else 5,50+i,(-5.,5.),.05 if 'BQ' in o.name else .035)
    RK=[o for o in s.objects if o.name.startswith(('ROCK_Bottom','ROCK_Left','ROCK_Right','ROCK_Far'))]
    for i,o in enumerate(RK):
        v,k=verts(o,True,(-4.5,3.6))
        if len(v)<100:continue
        up=k[:,2]>.05;d=max(1.,np.hypot(v[:,0],v[:,1]+CAMD).mean()/9);scatter(g,SH(),v[up],k[up],9,.035*d,.10*d,60+i,'BQ_GlowShroom',.6,3,.5,.12);scatter(g,FD(),v[k[:,2]>.35],k[k[:,2]>.35],5,.22*d,.5*d,80+i,'BQ_GlowFiddle',.9,4,.4,.2) if (k[:,2]>.35).sum()>50 else None;climb(g,o,5,90+i,(-4.5,3.6),.02,.8)
    for i,o in enumerate(BG):v,k=verts(o,True,(-3.5,3.5));len(v)>99 and scatter(g,SH(),v,k,10,.05,.15,120+i,'BQ_GlowShroom',.45,3,.9,.2)
    pts=[]
    HU=r.uniform(-.35,1.8,16)   # 몇 군데에 무리 지어 늘어진다
    for i in range(120):
        u=HU[r.integers(16)]+r.normal(0,.035);d=r.uniform(5.5,17);q=P(u,r.uniform(-.14,.20),d);pts.append((*q,float(np.exp(r.uniform(np.log(.18),np.log(1.1))))*d/8))
    threads(g,pts,7);dv.light(C['LIGHTS'],'BQ_RimTrunkR','AREA',(.55,4.5,.7),(1.36,3.2,-.35),20.,(.22,.72,.95),.9);
    if os.environ.get('RIM'):   # 검은 덩어리로 뭉친 덤불·나무 기둥·수관 뒤에서 넘어오는 청록 역광
        k=float(os.environ['RIM']);loosevines();shiftclump()
        for nm,p,to,e,sz in(('Bush',(2.95,4.35,1.15),(2.1,2.95,-.25),40.,.9),('CanopyR',(3.3,4.7,1.9),(2.75,3.25,.75),18.,.9),('ColumnR',(3.75,10.5,1.9),(2.45,9.6,.25),60.,1.2),('BushL',(-2.9,4.2,.35),(-2.2,2.8,-.95),12.,.8)):dv.light(C['LIGHTS'],'BQ_Rim'+nm,'AREA',p,to,e*k,(.22,.72,.88),sz)
    print('BQ forest jungle',flush=True)
_S={}
def SH():_S.setdefault('s',None);_S['s']=_S['s'] or shrooms();return _S['s']
def FD():_S.setdefault('f',None);_S['f']=_S['f'] or fiddles();return _S['f']
# ---------------------------------------------------------------- 1인칭
def pov():
    s=bpy.context.scene;C={c.name:c for c in D.collections};g=C['POV_05_AlienGlow'];p7=C['POV_07_Pathside'];bpy.context.view_layer.update();r=np.random.default_rng(43);cleanbloom()
    TR=[o for o in s.objects if o.name.startswith(('POV_SideTree','POV_Trunk','POV_FallenGiant'))];G=[o for o in s.objects if o.name.startswith('BQ_Giant')]
    for i,o in enumerate(TR+G):climb(g,o,9 if 'Side' in o.name else 6,50+i,(-2.7,5.5),.05 if o in G else .030,.55 if 'Side' in o.name else .8)
    epi(p7,[o for o in s.objects if o.name.startswith('POV_Trunk')]+G,16,3,(-2.5,5.),.3,.8)
    RK=[o for o in s.objects if o.name.startswith('POV_Boulder')]+TR+[D.objects['POV_Ground']]
    for i,o in enumerate(RK):
        v,k=verts(o,False,(-2.62,3.));a=(k[:,2]>-.1)&(np.hypot(v[:,0]-1,v[:,1]-4)<13)&(v[:,1]>-1.5);v,k=v[a],k[a]
        if len(v)<100:continue
        big=o.name=='POV_Ground';scatter(g,SH(),v,k,60 if big else 7,.03,.09,60+i,'BQ_GlowShroom',.55,3,.45,.15)
        if (k[:,2]>.5).sum()>60:scatter(g,FD(),v[k[:,2]>.5],k[k[:,2]>.5],34 if big else 0,.14,.34,90+i,'BQ_GlowFiddle',.9,4,.35,.25)
        if not big:climb(g,o,3,130+i,(-2.7,3.),.02,.8)
    # 물가 발광 조류: 수면 높이와 만나는 땅·바위를 따라 작은 알갱이
    A=[]
    for o in RK:v,k=verts(o,False,(-2.76,-2.64));A.append(v)
    A=np.concatenate(A);A=A[(np.hypot(A[:,0]-1,A[:,1]-6)<11)];nn=fbm2(A);n3=fbm2(A*np.array([5.5,5.5,1.]));A=A[(nn>.03)&(n3>.05)];A=A[r.permutation(len(A))[:3600]];mb=MB()
    for p in A:q=int(r.integers(1,4));[mb.grids(BALL[:,::2,::2]*(float(np.exp(r.uniform(np.log(.0016),np.log(.0085))))*np.array([r.uniform(1,3.6),r.uniform(1,2.2),.22]))+[p[0]+r.normal(0,.11),p[1]+r.normal(0,.11),-2.697],np.zeros((3,3,2))) for _ in range(q+1)]
    o=D.objects.new('BQ_GlowAlgae',mb.mesh('BQ_GlowAlgae',[gmat('BQ_Algae',.42,(.03,.06,.06),'pos')]));g.objects.link(o)
    for p in A[::260]:glight(g,p+[0,0,.10],.35,TEAL)
    pts=[(r.uniform(-9,10),y,r.uniform(2.2,5.),r.uniform(.4,2.6)) for y in r.uniform(3.6,13.5,150)];threads(g,pts,7)
    for o in s.objects:
        if o.type=='LIGHT' and not o.hide_render and 'BQ_Glow' not in o.name:print('BQ 광원',o.name,[round(x,1) for x in o.matrix_world.translation],round(o.data.energy,1),[round(x,2) for x in o.data.color],flush=True)
    # 물거품: 눈덩이 대신 잘고 얇은 거품 줄
    m=D.materials['POV_Pool'].node_tree.nodes;m['Noise Texture'].inputs['Scale'].default_value=9.5;m['Map Range'].inputs[1].default_value=.53;m['Map Range'].inputs[2].default_value=.80
    for i in m['Mix'].inputs:
        if i.type=='RGBA' and i.default_value[0]>.3:i.default_value=(.20,.29,.36,1)
    for k in range(27,41):   # 꽃을 숨겨 광원만 남았던 길가 불빛 (오른쪽 줄기의 파란 얼룩)
        q=D.objects.get('POV_Bloom_%02d'%k)
        if q:q.hide_render=True
    rim=C['POV_LIGHTS'] if 'POV_LIGHTS' in C else g
    dv.light(rim,'BQ_RimTrunkR','AREA',(1.05,3.1,.9),(2.05,1.75,-.1),26.,(.22,.74,.92),.9)
    dv.light(rim,'BQ_RimTrunkL','AREA',(-1.9,2.5,.7),(-1.02,1.15,-.35),9.,(.24,.70,.95),.8)
    print('BQ forest pov',flush=True)
def fbm2(v):
    from jlib_src import fbm
    return fbm(v*np.array([.8,.8,.2]),3)

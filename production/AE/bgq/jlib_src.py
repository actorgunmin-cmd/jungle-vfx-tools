"""Geometry + material library for the canopy set. All plants are real meshes."""
import bpy, numpy as np, math
from mathutils import Matrix, Vector
rng=np.random.default_rng(1307)
LENS=70.216; CAMD=2.3; CAM=np.array([0,-CAMD,0.]); W_=36/LENS; H_=W_*9/16   # f180 camera estimate, actor plane = world origin
def P(u,v,d): return np.array([(u-.5)*d*W_, d-CAMD, (.5-v)*d*H_])   # f180 frame coords (0..1, y down) + depth(m) -> world
def nz(a): return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
# ------------------------------------------------------------------ noise
_p=np.random.default_rng(5).permutation(256); _p=np.concatenate([_p,_p,_p])
_g=nz(np.random.default_rng(6).normal(size=(256,3)))
def perlin(q):
    i=np.floor(q).astype(int); f=q-i; i&=255; w=f*f*f*(f*(f*6-15)+10); r=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1):
                h=_p[_p[_p[i[...,0]+a]+i[...,1]+b]+i[...,2]+c]
                r=r+(_g[h]*(f-np.array([a,b,c]))).sum(-1)*(w[...,0] if a else 1-w[...,0])*(w[...,1] if b else 1-w[...,1])*(w[...,2] if c else 1-w[...,2])
    return r
def fbm(q,o=5,g=.5):
    r=0;a=1
    for k in range(o): r=r+a*perlin(q*2**k+k*17.3); a*=g
    return r
def ridged(q,o=5):
    r=0;a=.5
    for k in range(o): r=r+a*(1-2*np.abs(perlin(q*2**k+k*9.1))); a*=.5
    return r
# ------------------------------------------------------------------ mesh accumulator
class MB:
    def __init__(s): s.v=[];s.f=[];s.uv=[];s.m=[];s.n=0
    def add(s,v,f,uv,m=0):
        s.v.append(v.reshape(-1,3));s.f.append(f+s.n);s.uv.append(uv.reshape(-1,2));s.m.append(np.full(len(f),m));s.n+=len(s.v[-1])
    def grids(s,V,UV,m=0,wrap=False):
        """V (K,nu,nv,3)"""
        K,a,b=V.shape[:3]; i,j=np.meshgrid(np.arange(a-1),np.arange(b if wrap else b-1),indexing='ij'); j2=(j+1)%b
        q=np.stack([i*b+j,(i)*b+j2,(i+1)*b+j2,(i+1)*b+j],-1).reshape(-1,4)
        s.add(V,(q[None]+(np.arange(K)*a*b)[:,None,None]).reshape(-1,4),np.broadcast_to(UV,V.shape[:3]+(2,)),m)
    def mesh(s,name,mats,smooth=True):
        v=np.concatenate(s.v).astype(np.float32);f=np.concatenate(s.f);uv=np.concatenate(s.uv);m=np.concatenate(s.m)
        me=bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel())
        me.loops.add(f.size); me.loops.foreach_set('vertex_index',f.ravel().astype(np.int32))
        me.polygons.add(len(f)); me.polygons.foreach_set('loop_start',np.arange(0,f.size,4,dtype=np.int32))
        for x in mats: me.materials.append(x)
        me.polygons.foreach_set('material_index',m.astype(np.int32))
        l=me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',uv[f.ravel()].astype(np.float32).ravel())
        me.update(calc_edges=True)
        if smooth: me.shade_smooth()
        return me
# ------------------------------------------------------------------ leaves
VN,VK=10,1.5
def o_broad(u): w=u**.62*np.maximum(1-u,0)**1.12; return w/w.max()
def o_blade(u): w=u**.42*np.maximum(1-u,0)**.75; return w/w.max()
def o_small(u): w=u**.5*np.maximum(1-u,0)**.6; return w/w.max()
def leaves(mb,base,D,N,L,W,nu=5,nv=3,droop=.2,fold=.35,outline=o_small,wave=0,quilt=0,mat=0,twist=0,ret=False):
    base=np.atleast_2d(base);K=len(base); br=lambda a:np.broadcast_to(np.asarray(a,float),(K,))
    D=nz(np.broadcast_to(D,(K,3)));N=np.broadcast_to(N,(K,3));L=br(L);W=br(W);droop=br(droop)
    S=nz(np.cross(D,N)); u=np.linspace(0,1,nu);s=np.linspace(-1,1,nv); G=np.array([0,0,-1.])
    c=base[:,None]+D[:,None]*(L[:,None]*u)[...,None]+G*(droop*L)[:,None,None]*(u**2)[None,:,None]
    T=nz(D[:,None]+G*2*droop[:,None,None]*u[None,:,None])
    Su=np.broadcast_to(S[:,None],T.shape)
    if np.any(twist):
        a=(br(twist)[:,None]*u)[...,None]; X=np.cross(T,Su); Su=Su*np.cos(a)+X*np.sin(a)
    Nu=nz(np.cross(Su,T)); w=(W[:,None]*.5*np.maximum(outline(u),.012)[None])
    ph=rng.uniform(0,6.28,(K,1,1)); as_=np.abs(s)
    h=fold*w[...,None]*as_**1.3
    if wave: h=h+wave*W[:,None,None]*np.sin(u[None,:,None]*17+ph+(s>0)*2.1)*(as_**2)*(w/W[:,None]*2)[...,None]
    if quilt: h=h+quilt*W[:,None,None]*np.sqrt(np.abs(np.sin(np.pi*(u[None,:,None]*VN-as_*VK))))*(1-as_**4)*np.minimum(1,as_*5)*(w/W[:,None]*2)[...,None]
    V=c[:,:,None]+Su[:,:,None]*(w[...,None]*s)[...,None]+Nu[:,:,None]*h[...,None]
    UV=np.stack(np.broadcast_arrays(s[None]*.5+.5,u[:,None]),-1)
    mb.grids(V,UV,mat)
    if ret: return V,Nu
def frames(path):
    T=nz(np.gradient(path,axis=0)); ref=np.array([0,0,1.]) if abs(T[0][2])<.9 else np.array([1.,0,0]); n=nz(np.cross(np.cross(T[0],ref),T[0])); A=[n]
    for t in T[1:]: n=nz(n-t*(n@t)); A.append(n)
    A=np.array(A); return T,A,np.cross(T,A)
def tube(mb,path,r,nr=10,mat=0,rib=0,twist=0,bump=0,seed=0):
    path=np.asarray(path,float); n=len(path); T,A,B=frames(path); r=np.broadcast_to(r,(n,)); th=np.linspace(0,2*np.pi,nr,endpoint=False)
    ln=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))])
    R=r[:,None]*(1+rib*np.cos(3*th[None]+twist*ln[:,None])+0*th)
    if bump:
        q=np.stack([np.cos(th)[None]*1.2+0*ln[:,None],np.sin(th)[None]*1.2+0*ln[:,None],ln[:,None]/max(r.max(),1e-4)*.35+0*th[None]],-1)+seed; R=R*(1+bump*fbm(q,4))
    V=path[:,None]+A[:,None]*(R*np.cos(th))[...,None]+B[:,None]*(R*np.sin(th))[...,None]
    UV=np.stack(np.broadcast_arrays(th[None]/6.2832,ln[:,None]),-1); mb.grids(V[None],UV,mat,wrap=True)
def spline(pts,n):
    p=np.asarray(pts,float); p=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]); m=len(p)-3; t=np.linspace(0,m-1e-6,n); i=t.astype(int); f=(t-i)[:,None]
    a,b,c,d=p[i],p[i+1],p[i+2],p[i+3]; return .5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3)
# cube-sphere drop
def _ball(k=5):
    a=np.linspace(-1,1,k); x,y=np.meshgrid(a,a,indexing='ij'); o=np.ones_like(x); F=[]
    for ax in range(3):
        for sg in(1,-1):
            q=[None]*3;q[ax]=o*sg;q[(ax+1)%3]=x;q[(ax+2)%3]=-y*sg;F.append(np.stack(q,-1))
    return nz(np.array(F))
BALL=_ball(5)
def drops(mb,c,r,axis=None,flat=1,mat=0,hang=0):
    """flattened/teardrop beads; c (K,3), r (K,), axis (K,3)=surface normal"""
    for i in range(len(c)):
        V=BALL*r[i]
        if axis is not None: z=axis[i]; h=(V@z)[...,None]; V=V-h*z*(1-flat)
        if hang: up=np.maximum(V[...,2:],0)/r[i]; V=V*np.array([1,1,1.])*(1-np.concatenate([up*.75,up*.75,0*up],-1))+np.concatenate([0*up,0*up,up**2*hang*r[i]],-1)
        mb.grids(V+c[i],np.zeros((5,5,2)),mat)
def frond(mb,path,up,L,W,n,ang=55,droop=.35,kind='simple',mat=0,stem=1,r0=.004,nu=5,nv=3,taper=None,fold=.4,jit=.08):
    """pinnate frond along world path. kind 'bip' = twice divided fern."""
    path=np.asarray(path,float);T=nz(np.gradient(path,axis=0)); t=np.linspace(.1,.985,n); ix=t*(len(path)-1); i0=np.minimum(ix.astype(int),len(path)-2);f=(ix-i0)[:,None]
    p=path[i0]*(1-f)+path[i0+1]*f; tt=nz(T[i0]*(1-f)+T[i0+1]*f); U=nz(up-tt*(tt@up)[:,None]) if up.ndim==1 else up
    B=np.cross(tt,U); tube(mb,path,r0*np.linspace(1,.2,len(path)),6,stem)
    tp=taper(t) if taper else np.sin(np.pi*np.clip(t*.86+.12,0,1))**.75
    a=np.radians(ang)*(1-.35*t)+rng.normal(0,jit,n)
    for sd in(1,-1):
        D=nz(B*sd*np.sin(a)[:,None]+tt*np.cos(a)[:,None]+U*.12+rng.normal(0,jit*.6,(n,3))); LL=L*tp*rng.uniform(.88,1.08,n)
        if kind=='simple': leaves(mb,p,D,U,LL,W*(.55+.45*tp),nu,nv,droop*rng.uniform(.6,1.4,n),fold,o_blade,mat=mat)
        else:
            m=11; q=np.linspace(.06,.95,m); G=np.array([0,0,-1.])
            pp=(p[:,None]+D[:,None]*(LL[:,None]*q)[...,None]+G*(droop*LL)[:,None,None]*(q**2)[None,:,None]).reshape(-1,3)
            dd=nz(D[:,None]+G*2*droop*q[None,:,None]).reshape(-1,3); uu=np.repeat(U,m,0); bb=nz(np.cross(dd,uu)); lq=(LL[:,None]*.27*(1.02-q)**.62*(.75+.25*np.minimum(1,q*6))).ravel()
            for s2 in(1,-1):
                leaves(mb,pp,nz(bb*s2*.86+dd*.5),uu,lq,lq*.44,4,3,.15,.3,o_small,mat=mat)
            leaves(mb,p,D,U,LL,.0022+0*LL,5,2,droop,0,o_blade,mat=stem)
# ------------------------------------------------------------------ node helper
class NT:
    def __init__(s,nt): s.t=nt;s.x=0
    def n(s,ty,inp=None,**kw):
        k=s.t.nodes.new(ty); s.x+=1; k.location=(s.x%14*190-1800,-(s.x//14)*260)
        for a,b in kw.items(): setattr(k,a,b)
        for a,b in (inp or {}).items():
            sk=k.inputs[a]
            if isinstance(b,bpy.types.NodeSocket): s.t.links.new(b,sk)
            else: sk.default_value=b
        return k
    def m(s,op,a,b=0.,c=None,clamp=False):
        d={0:a,1:b}
        if c is not None:d[2]=c
        return s.n('ShaderNodeMath',d,operation=op,use_clamp=clamp).outputs[0]
    def rng(s,v,a,b,c=0.,d=1.,smooth=True): return s.n('ShaderNodeMapRange',{0:v,1:a,2:b,3:c,4:d},interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR').outputs[0]
    def mix(s,f,a,b): return s.n('ShaderNodeMix',{0:f,6:a,7:b},data_type='RGBA').outputs[2]
    def noise(s,vec,scale,det=4,rough=.55,four=None):
        d={'Vector':vec,'Scale':scale,'Detail':det,'Roughness':rough}
        k=s.n('ShaderNodeTexNoise',d,noise_dimensions='4D' if four is not None else '3D')
        if four is not None: s.t.links.new(four,k.inputs['W'])
        return k.outputs[0]
    def time(s,k):
        v=s.n('ShaderNodeValue'); d=v.outputs[0].driver_add('default_value').driver; d.expression='frame*%g'%k; return v.outputs[0]
def col(r,g,b): return (r,g,b,1)
def fog_group():
    """screen-direction controlled aerial perspective. Camera rays only -> noise-free, physically keyed on distance."""
    g=bpy.data.node_groups.new('JUNGLE_FOG','ShaderNodeTree'); I=g.interface
    I.new_socket('Shader',in_out='INPUT',socket_type='NodeSocketShader')
    x=I.new_socket('Density',in_out='INPUT',socket_type='NodeSocketFloat'); x.default_value=1
    I.new_socket('Shader',in_out='OUTPUT',socket_type='NodeSocketShader'); I.new_socket('FogColor',in_out='OUTPUT',socket_type='NodeSocketColor')
    N=NT(g); gi=N.n('NodeGroupInput'); go=N.n('NodeGroupOutput'); ge=N.n('ShaderNodeNewGeometry')
    d=N.n('ShaderNodeVectorMath',{0:ge.outputs['Incoming'],'Scale':-1.},operation='SCALE').outputs[0]; s=N.n('ShaderNodeSeparateXYZ',{0:d})
    y=N.m('MAXIMUM',s.outputs[1],.05); u=N.m('ADD',N.m('DIVIDE',N.m('DIVIDE',s.outputs[0],y),W_),.5); v=N.m('SUBTRACT',.5,N.m('DIVIDE',N.m('DIVIDE',s.outputs[2],y),H_))
    def gauss(cu,cv,ru,rv):
        a=N.m('POWER',N.m('ABSOLUTE',N.m('DIVIDE',N.m('SUBTRACT',u,cu),ru)),2.);b=N.m('POWER',N.m('ABSOLUTE',N.m('DIVIDE',N.m('SUBTRACT',v,cv),rv)),2.); return N.m('EXPONENT',N.m('MULTIPLY',N.m('ADD',a,b),-1.))
    t=N.time(.004); wis=N.noise(d,5.,5,.55,t); wis=N.rng(wis,.3,.72,.45,1.45)
    c=N.n('ShaderNodeVectorMath',{0:(.0066,.0170,.0310),1:(0,0,0)},operation='ADD').outputs[0]
    for (cu,cv,ru,rv,cc) in [(.690,.10,.10,.30,(0.0594,0.1320,0.2204)),(.66,.48,.24,.34,(0.0216,0.0528,0.0897)),(.690,.58,.065,.13,(0.0281,0.0640,0.1064)),(.42,.95,.60,.26,(0.0194,0.0480,0.0821)),(.17,.36,.17,.26,(0.0086,0.0216,0.0380)),
                             (1.42,.18,.14,.34,(0.0410,0.0944,0.1596)),(1.35,.80,.45,.3,(0.0173,0.0432,0.0745)),(-.22,.35,.13,.4,(0.0151,0.0384,0.0669))]:
        k=N.n('ShaderNodeVectorMath',{0:cc,'Scale':gauss(cu,cv,ru,rv)},operation='SCALE').outputs[0]; c=N.n('ShaderNodeVectorMath',{0:c,1:k},operation='ADD').outputs[0]
    c=N.n('ShaderNodeVectorMath',{0:c,'Scale':wis},operation='SCALE').outputs[0]
    dist=N.n('ShaderNodeCameraData').outputs['View Distance']; z=N.n('ShaderNodeSeparateXYZ',{0:ge.outputs['Position']}).outputs[2]
    low=N.rng(v,.45,1.05,1.,2.1)
    k=N.m('MULTIPLY',N.m('MULTIPLY',N.m('MULTIPLY',N.m('MAXIMUM',N.m('SUBTRACT',dist,3.5),0.),-.040),gi.outputs['Density']),N.m('MULTIPLY',low,wis))
    f=N.m('SUBTRACT',1.,N.m('EXPONENT',k)); f=N.m('MULTIPLY',f,N.n('ShaderNodeLightPath').outputs['Is Camera Ray'])
    em=N.n('ShaderNodeEmission',{0:c,1:1.}); mx=N.n('ShaderNodeMixShader',{0:f,1:gi.outputs[0],2:em.outputs[0]})
    g.links.new(mx.outputs[0],go.inputs[0]); g.links.new(c,go.inputs[1]); return g
FOG=None
def mat(name,fn,fog=1.,disp=None):
    global FOG
    if FOG is None: FOG=fog_group()
    m=bpy.data.materials.new(name); 
    if m.node_tree is None: m.use_nodes=True
    m.node_tree.nodes.clear(); N=NT(m.node_tree); sh=fn(N); o=N.n('ShaderNodeOutputMaterial')
    if fog: g=N.n('ShaderNodeGroup',node_tree=FOG); N.t.links.new(sh,g.inputs[0]); g.inputs['Density'].default_value=fog; sh=g.outputs[0]
    N.t.links.new(sh,o.inputs[0]); return m
def leaf_mat(name,c1,c2,rough=.27,vein=VN,k=VK,coat=.3,trans=.22,alien=False,scale=60,fog=1.,blade=False):
    def f(N):
        uv=N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]; s=N.n('ShaderNodeSeparateXYZ',{0:uv}); a=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('MULTIPLY',s.outputs[0],2.),1.)); y=s.outputs[1]
        rib=N.rng(a,.015,.075,1,0)
        if blade: ph=N.m('MULTIPLY',a,7.)
        else: ph=N.m('SUBTRACT',N.m('MULTIPLY',y,float(vein)),N.m('MULTIPLY',a,k))
        tri=N.m('PINGPONG',ph,.5); lat=N.rng(tri,.0,.085 if not blade else .2,1,0)
        ob=N.n('ShaderNodeTexCoord').outputs['Object']; oi=N.n('ShaderNodeObjectInfo').outputs['Random']
        big=N.noise(ob,scale*.25,5); fine=N.n('ShaderNodeTexVoronoi',{'Vector':ob,'Scale':scale*7.},feature='DISTANCE_TO_EDGE').outputs[0]
        c=N.mix(N.rng(big,.32,.7),col(*c1),col(*c2)); c=N.mix(N.m('MULTIPLY',N.m('MAXIMUM',rib,N.m('MULTIPLY',lat,.5)),.55),c,col(c2[0]*2.6+.01,c2[1]*2.1+.01,c2[2]*2.)) 
        c=N.n('ShaderNodeHueSaturation',{'Hue':N.rng(oi,0,1,.475,.53,False),'Saturation':.95,'Value':N.rng(oi,0,1,.65,1.3,False),'Color':c}).outputs[0]
        blot=N.rng(N.noise(ob,scale*.8,6,.7),.62,.75); c=N.mix(N.m('MULTIPLY',blot,.55),c,col(.012,.014,.006))
        h=N.m('ADD',N.m('MULTIPLY',rib,-1.0),N.m('ADD',N.m('MULTIPLY',lat,-.6),N.m('MULTIPLY',N.rng(fine,0,.12),.22)))
        bp=N.n('ShaderNodeBump',{'Strength':.35,'Distance':.0012,'Height':h}).outputs[0]
        r=N.m('ADD',rough,N.m('MULTIPLY',N.m('SUBTRACT',big,.5),.35),clamp=True)
        b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':r,'Specular IOR Level':.55,'Coat Weight':coat,'Coat Roughness':.12,'Normal':bp})
        t=N.n('ShaderNodeBsdfTranslucent',{'Color':N.mix(.5,c,col(.045,.12,.04)),'Normal':bp})
        sh=N.n('ShaderNodeMixShader',{0:trans,1:b.outputs[0],2:t.outputs[0]}).outputs[0]
        if alien:
            sx=N.m('SUBTRACT',N.m('MULTIPLY',s.outputs[0],2.),1.); lane=N.m('FLOOR',N.m('MULTIPLY',N.m('ADD',sx,1.),1.5)); fr=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('FRACT',N.m('MULTIPLY',N.m('ADD',sx,1.),1.5)),.5))
            nn=N.noise(N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',y,7.),1:N.m('MULTIPLY',lane,7.3),2:N.m('MULTIPLY',N.noise(ob,1.1,0),22.)}).outputs[0],1.,0)
            tip=N.rng(nn,.665,.83); wd=N.m('MULTIPLY',tip,.26); core=N.m('MULTIPLY',N.rng(N.m('DIVIDE',fr,N.m('MAXIMUM',wd,.001)),.1,1.,1,0),N.rng(nn,.665,.72)); br=N.m('MULTIPLY',core,N.rng(N.noise(ob,170.,1),.35,.62,.12,1.5))
            e=N.n('ShaderNodeEmission',{0:col(.02,.80,.72),1:N.m('MULTIPLY',br,1.25)}); sh=N.n('ShaderNodeAddShader',{0:sh,1:e.outputs[0]}).outputs[0]
        return sh
    return mat(name,f,fog)
def rock_mat(name,moss=1.,scale=1.):
    def f(N):
        ge=N.n('ShaderNodeNewGeometry'); po=ge.outputs['Position']; s=N.n('ShaderNodeSeparateXYZ',{0:ge.outputs['Normal']})
        st=N.n('ShaderNodeMapping',{'Vector':po,'Scale':(1,1,.18)}).outputs[0]
        n1=N.noise(po,1.7*scale,8,.62); n2=N.noise(st,5*scale,8,.65); n3=N.noise(po,26*scale,6,.7); vo=N.n('ShaderNodeTexVoronoi',{'Vector':po,'Scale':75*scale}).outputs[0]
        c=N.mix(N.rng(n2,.3,.7),col(.010,.012,.015),col(.052,.058,.062)); mk=N.rng(N.m('ADD',N.m('MULTIPLY',s.outputs[2],.42),N.m('ADD',n1,N.m('MULTIPLY',n3,.35))),.58,.82,0,moss)
        c=N.mix(mk,c,N.mix(N.rng(n3,.3,.7),col(.010,.026,.008),col(.040,.085,.022)))
        h=N.m('ADD',N.m('MULTIPLY',n2,.6),N.m('ADD',N.m('MULTIPLY',n3,.35),N.m('MULTIPLY',N.m('MULTIPLY',vo,mk),-.25)))
        bp=N.n('ShaderNodeBump',{'Strength':.8,'Distance':.05/scale,'Height':h}).outputs[0]
        return N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':N.rng(mk,0,1,.24,.8),'Coat Weight':N.rng(mk,0,1,.4,0),'Coat Roughness':.12,'Normal':bp}).outputs[0]
    return mat(name,f)
def bark_mat():
    def f(N):
        ob=N.n('ShaderNodeTexCoord').outputs['Object']; uv=N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]; n=N.noise(ob,28,7,.65); ln=N.noise(N.n('ShaderNodeMapping',{'Vector':uv,'Scale':(16,14,1)}).outputs[0],1.,5,.6); m=N.rng(N.noise(ob,7,6,.65),.46,.62)
        c=N.mix(N.rng(ln,.3,.7),col(.012,.009,.007),col(.062,.050,.036)); c=N.mix(m,c,N.mix(n,col(.012,.03,.008),col(.04,.075,.02)))
        bp=N.n('ShaderNodeBump',{'Strength':.9,'Distance':.006,'Height':N.m('ADD',N.m('MULTIPLY',ln,.8),N.m('MULTIPLY',n,.6))}).outputs[0]
        return N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':N.rng(m,0,1,.33,.75),'Coat Weight':.25,'Coat Roughness':.2,'Normal':bp}).outputs[0]
    return mat('MAT_Bark_Wet',f)
def water_mat(): return mat('MAT_Dew',lambda N:N.n('ShaderNodeBsdfPrincipled',{'Base Color':col(.92,.98,1),'Roughness':.02,'IOR':1.333,'Transmission Weight':.88,'Specular IOR Level':.8}).outputs[0],0)
def fall_mat():
    def f(N):
        uv=N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]; s=N.n('ShaderNodeSeparateXYZ',{0:uv}); oi=N.n('ShaderNodeObjectInfo').outputs['Random']; t=N.time(.034)
        y=N.m('SUBTRACT',s.outputs[1],t)
        def st(fx,fy,k,det): return N.noise(N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',s.outputs[0],fx),1:N.m('MULTIPLY',y,fy),2:N.m('MULTIPLY',oi,k)}).outputs[0],1.,det,.66)
        a=st(2.6,9.,40.,5); b=st(9.,30.,9.,5)      # falling clumps + fine threads
        e=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('MULTIPLY',s.outputs[0],2.),1.))
        al=N.m('MULTIPLY',N.rng(N.m('ADD',N.m('MULTIPLY',a,.6),N.m('MULTIPLY',b,.4)),.37,.66,.0,1),N.rng(e,.1,1.,1,0)); al=N.m('MULTIPLY',al,N.rng(s.outputs[1],0,.02,.0,1))
        d=N.n('ShaderNodeBsdfDiffuse',{0:col(.12,.18,.22)}); em=N.n('ShaderNodeEmission',{0:col(.20,.50,.80),1:N.rng(N.m('MULTIPLY',a,b),.12,.42,.10,.95)}); ad=N.n('ShaderNodeAddShader',{0:d.outputs[0],1:em.outputs[0]})
        al2=N.m('MULTIPLY',al,N.rng(s.outputs[1],.30,.95,1.,0.))
        return N.n('ShaderNodeMixShader',{0:N.m('MULTIPLY',al2,.85),1:N.n('ShaderNodeBsdfTransparent').outputs[0],2:ad.outputs[0]}).outputs[0]
    # fog would tint the transparent part too, so depth haze is handled by the emission level
    return mat('MAT_Waterfall',f,0)
def glow_mat(name,c,st,facing=True):
    def f(N):
        if not facing: return N.n('ShaderNodeEmission',{0:col(*c),1:st}).outputs[0]
        lw=N.n('ShaderNodeLayerWeight',{0:.35}).outputs['Facing']; uv=N.n('ShaderNodeSeparateXYZ',{0:N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0]}); vein=N.rng(N.m('PINGPONG',N.m('MULTIPLY',uv.outputs[0],5.),.5),0,.16,1,0)
        e=N.n('ShaderNodeEmission',{0:col(*c),1:N.m('MULTIPLY',N.m('ADD',N.rng(lw,.1,1,.10,1.),N.m('MULTIPLY',vein,.55)),st)}); g=N.n('ShaderNodeBsdfPrincipled',{'Base Color':col(.1,.5,.7),'Roughness':.15,'Transmission Weight':.0,'Alpha':.12})
        return N.n('ShaderNodeAddShader',{0:N.n('ShaderNodeMixShader',{0:.82,1:g.outputs[0],2:N.n('ShaderNodeBsdfTransparent').outputs[0]}).outputs[0],1:e.outputs[0]}).outputs[0]
    return mat(name,f,0)

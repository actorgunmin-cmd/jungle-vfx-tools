"""초안 세트 디벨롭. 원본 blend를 연 상태에서 메모리 안에서만 재질·조명·식물을 올린다 (저장하지 않는다).
텍스처: Surface/textures (직접 만든 잎·물, ambientCG CC0 바위·이끼·껍질). 추가 식물 메시: UEForest/Source/mesh (직접 만든 것)."""
import bpy,sys,os,math,time,numpy as np
from mathutils import Matrix,Vector
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H)
from jlib_src import NT,col,P,nz,W_,H_,CAMD
TX='E:/GreenScreen_3D/Surface/textures/SRF_';MS='E:/GreenScreen_3D/UEForest/Source/mesh/'
def im(n):
    f=TX+n+'.png';i=bpy.data.images.get(n) or bpy.data.images.load(f);i.name=n;i.colorspace_settings.name='Non-Color';return i
def tex(N,n,v,box=False,**k):
    t=N.n('ShaderNodeTexImage',{'Vector':v},image=im(n),**({'projection':'BOX','projection_blend':.35} if box else {}));s=N.n('ShaderNodeSeparateColor',{0:t.outputs[0]});return s.outputs
def fm(N,f,a,b):return N.n('ShaderNodeMix',{0:f,2:a,3:b},data_type='FLOAT').outputs[0]
def rebuild(m,fn,mul=1.):
    nt=m.node_tree;fog=None
    for n in nt.nodes:
        if n.type=='GROUP' and n.node_tree and n.node_tree.name=='JUNGLE_FOG':fog=n.inputs['Density'].default_value
    nt.nodes.clear();N=NT(nt);sh=fn(N);o=N.n('ShaderNodeOutputMaterial');dp=None
    if isinstance(sh,tuple):sh,dp=sh
    if fog is not None:g=N.n('ShaderNodeGroup',node_tree=bpy.data.node_groups['JUNGLE_FOG']);nt.links.new(sh,g.inputs[0]);g.inputs['Density'].default_value=max(fog,.35)*mul;sh=g.outputs[0]
    nt.links.new(sh,o.inputs[0])
    if dp is not None:nt.links.new(dp,o.inputs[2]);m.displacement_method='BOTH'
    return m
def leaf(c1,c2,kind='LeafBroad',tr=.42,rough=.40,wet=.6,glow=.80,gl=1.,veinl=1.7,drops=1.,spec=.30):
    def f(N):
        uv=N.n('ShaderNodeUVMap',uv_map='UVMap').outputs[0];s=N.n('ShaderNodeSeparateXYZ',{0:uv});v=tex(N,kind+'_Vein_Wear_Tone',uv);h=tex(N,kind+'_Height',uv)[0];ve,we,to=v[0],v[1],v[2]
        ob=N.n('ShaderNodeTexCoord').outputs['Object'];oi=N.n('ShaderNodeObjectInfo').outputs['Random'];r2=N.m('FRACT',N.m('MULTIPLY',oi,37.31));r3=N.m('FRACT',N.m('MULTIPLY',oi,113.7))
        big=N.noise(ob,9.,5,.6);c=N.mix(N.rng(N.m('ADD',N.m('MULTIPLY',to,.5),N.m('MULTIPLY',big,.7)),.30,.85),col(*c1),col(*c2))
        c=N.mix(N.m('MULTIPLY',ve,.62),c,col(c2[0]*veinl+.012,c2[1]*veinl+.010,c2[2]*veinl+.006))
        c=N.n('ShaderNodeHueSaturation',{'Hue':N.rng(oi,0,1,.450,.545,False),'Saturation':N.rng(r2,0,1,.66,1.08,False),'Value':N.rng(r3,0,1,.50,1.45,False),'Color':c}).outputs[0]
        old=N.m('MULTIPLY',N.rng(N.m('ADD',we,N.m('MULTIPLY',N.m('SUBTRACT',big,.5),.8)),.35,.95),N.rng(r2,.55,.98,.05,.45));c=N.mix(old,c,col(.024,.044,.020))
        tipy=N.m('MULTIPLY',N.rng(N.m('ADD',s.outputs[1],N.m('MULTIPLY',N.m('SUBTRACT',big,.5),.35)),.80,1.02),N.rng(r3,.45,.9,.0,.75));c=N.mix(tipy,c,col(.085,.078,.022))
        film=N.rng(N.noise(ob,16.,4,.62),.50,.66);film=N.m('MULTIPLY',film,wet)
        bp=N.n('ShaderNodeBump',{'Strength':.55,'Distance':.0016,'Height':N.m('ADD',h,N.m('MULTIPLY',N.noise(ob,140.,3),.10))}).outputs[0]
        if drops:
            near=N.rng(N.n('ShaderNodeCameraData').outputs['View Distance'],3.4,6.5,drops,0.);e=(.62,1.12,1.936) if kind=='LeafBroad' else (.45,.55,2.);u_,v_=s.outputs[0],s.outputs[1]
            ol=N.m('MAXIMUM',N.m('MULTIPLY',N.m('MULTIPLY',N.m('POWER',N.m('MAXIMUM',v_,0.),e[0]),N.m('POWER',N.m('MAXIMUM',N.m('SUBTRACT',1.,v_),0.),e[1])),e[2]),.04);w_=N.n('ShaderNodeCombineXYZ',{0:N.m('ADD',N.m('MULTIPLY',N.m('MULTIPLY',N.m('SUBTRACT',u_,.5),ol),.34*3.4),N.m('MULTIPLY',r2,7.3)),1:N.m('ADD',N.m('MULTIPLY',v_,3.4),N.m('MULTIPLY',r3,5.1))}).outputs[0]
            dr=N.m('MULTIPLY',tex(N,'Water_Drop_Film_Speck',w_)[0],near);wh=tex(N,'Water_Height',w_)[0];bw=N.n('ShaderNodeBump',{'Strength':N.m('MULTIPLY',near,.9),'Distance':.0024,'Height':wh,'Normal':bp}).outputs[0]
        else:dr=0.;bw=bp
        b=N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':fm(N,dr,N.m('SUBTRACT',rough+.12,N.m('MULTIPLY',film,.24)),.05),'Specular IOR Level':spec,'Coat Weight':N.m('MAXIMUM',N.m('MULTIPLY',film,.28),dr),'Coat Roughness':.07,'Normal':bw})
        # 역광 투과: 잎살은 비치고 잎맥은 어둡게 남는다
        tc=N.n('ShaderNodeMix',{0:1.,6:c,7:col(1.9,2.0,1.5)},data_type='RGBA',blend_type='MULTIPLY').outputs[2];tc=N.mix(.35,tc,col(.020,.080,.046));tc=N.mix(N.m('MULTIPLY',ve,.72),tc,col(.006,.018,.008))
        t=N.n('ShaderNodeBsdfTranslucent',{'Color':tc,'Normal':bp});sh=N.n('ShaderNodeMixShader',{0:N.m('SUBTRACT',tr,N.m('MULTIPLY',old,tr*.5)),1:b.outputs[0],2:t.outputs[0]}).outputs[0]
        # 발광: 일부 포기만, 잎맥 옆의 작은 점과 아주 약한 맥
        q=N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',s.outputs[0],5.),1:N.m('MULTIPLY',s.outputs[1],13.),2:N.m('MULTIPLY',oi,50.)}).outputs[0];vo=N.n('ShaderNodeTexVoronoi',{'Vector':q,'Scale':1.,'Randomness':.9});cr=N.n('ShaderNodeSeparateColor',{0:vo.outputs['Color']}).outputs
        dot=N.m('MULTIPLY',N.rng(vo.outputs[0],.05,.20,1,0),N.rng(cr[0],.52,.60));on=N.rng(r2,glow,glow+.03);amt=N.m('MULTIPLY',on,N.m('ADD',N.m('MULTIPLY',dot,N.rng(cr[1],0,1,.5,2.4,False)),N.m('MULTIPLY',ve,.11)))
        gc=N.mix(N.rng(r3,.62,.66),col(.03,.82,.74),col(.36,.20,1.));gn=N.m('MULTIPLY',N.m('MULTIPLY',amt,.85*gl),1.);gn.node.label='BQG';e=N.n('ShaderNodeEmission',{0:gc,1:gn});out=N.n('ShaderNodeAddShader',{0:sh,1:e.outputs[0]}).outputs[0]
        if kind!='LeafBroad' or not drops:return out
        hv=N.n('ShaderNodeTexVoronoi',{'Vector':N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',s.outputs[0],3.2),1:N.m('MULTIPLY',s.outputs[1],8.5),2:N.m('MULTIPLY',oi,33.)}).outputs[0],'Scale':1.,'Randomness':1.});hc=N.n('ShaderNodeSeparateColor',{0:hv.outputs['Color']}).outputs
        hole=N.m('MULTIPLY',N.rng(N.m('ADD',hv.outputs[0],N.m('MULTIPLY',N.m('SUBTRACT',N.noise(uv,22.,3),.5),.22)),.15,.17,1.,0.),N.m('MULTIPLY',N.m('GREATER_THAN',hc[0],.93),N.m('GREATER_THAN',r2,.45)))
        sd=N.m('GREATER_THAN',s.outputs[0],.5);ed=N.m('ABSOLUTE',N.m('SUBTRACT',N.m('MULTIPLY',s.outputs[0],2.),1.));nx=N.noise(N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',s.outputs[1],11.),1:N.m('ADD',N.m('MULTIPLY',sd,9.),N.m('MULTIPLY',oi,57.)),2:N.m('MULTIPLY',ed,.5)}).outputs[0],1.,4,.62)
        cut=N.m('GREATER_THAN',ed,N.m('SUBTRACT',.985,N.m('MULTIPLY',N.rng(nx,.57,.70),.42)));return N.n('ShaderNodeMixShader',{0:N.m('MAXIMUM',hole,cut),1:out,2:N.n('ShaderNodeBsdfTransparent').outputs[0]}).outputs[0]
    return f
def lab(x):x.node.label='BQG';return x
def gdots(N,sh,po,ms,k=1.):
    """이끼 사이 작은 발광 점: 띄엄띄엄 무리로만"""
    vo=N.n('ShaderNodeTexVoronoi',{'Vector':po,'Scale':34.,'Randomness':1.});cr=N.n('ShaderNodeSeparateColor',{0:vo.outputs['Color']}).outputs;pt=N.rng(N.noise(po,.85,3,.55),.56,.68);d=N.m('MULTIPLY',N.m('MULTIPLY',N.rng(vo.outputs[0],.07,.24,1,0),N.rng(cr[0],.60,.70)),N.m('MULTIPLY',pt,N.rng(ms,.1,.6,.25,1.)))
    vs=N.m('MULTIPLY',N.m('MULTIPLY',pt,N.rng(ms,.4,.9)),.018);e=N.n('ShaderNodeEmission',{0:N.mix(N.rng(cr[2],.70,.74),col(.03,.80,.72),col(.34,.22,1.)),1:lab(N.m('MULTIPLY',N.m('ADD',N.m('MULTIPLY',d,N.rng(cr[1],0,1,.5,2.6,False)),vs),k))});return N.n('ShaderNodeAddShader',{0:sh,1:e.outputs[0]}).outputs[0]
def blooms(seed=9):
    """발광 꽃: 크기·밝기·색을 포기마다 다르게"""
    for n,b in (('MAT_Bloom_Core',None),('MAT_Bloom_Shell',None)):
        m=bpy.data.materials.get(n)
        if not m:continue
        N=NT(m.node_tree);oi=N.n('ShaderNodeObjectInfo').outputs['Random'];q=N.m('FRACT',N.m('MULTIPLY',oi,71.3))
        for e in [x for x in m.node_tree.nodes if x.type=='EMISSION']:
            g=N.rng(oi,0,1,.10,.85,False);c0=e.inputs[0].default_value[:];m.node_tree.links.new(N.mix(N.rng(q,.50,.56),N.mix(N.rng(q,.20,.24),col(.02,.72,.62),col(*c0[:3])),col(.26,.22,1.)),e.inputs[0]);s_=e.inputs[1]
            src=s_.links[0].from_socket if s_.is_linked else s_.default_value;m.node_tree.links.new(N.m('MULTIPLY',g,src),s_)
    r=np.random.default_rng(seed)
    for o in bpy.data.objects:
        if o.name.startswith('AlienBloom_'):k=r.uniform(.45,1.05);o.scale=[x*k for x in o.scale]
def bark(sc,bump=.010,disp=0.,rf=9.):
    def f(N):
        ob=N.n('ShaderNodeTexCoord').outputs['Object'];ge=N.n('ShaderNodeNewGeometry');nz_=N.n('ShaderNodeSeparateXYZ',{0:ge.outputs['Normal']}).outputs[2];v=N.n('ShaderNodeMapping',{'Vector':ob,'Scale':(sc,sc,sc*.55)}).outputs[0]
        b=tex(N,'Bark_H_Alb_Rgh',v,True);m=tex(N,'Moss_H_Alb_Rgh',N.n('ShaderNodeVectorMath',{0:ob,'Scale':sc*1.6},operation='SCALE').outputs[0],True);n=N.noise(ob,sc*1.1,6,.62);n2=N.noise(ob,sc*4.,5,.65)
        ms=N.rng(N.m('ADD',N.m('ADD',N.m('MULTIPLY',nz_,.16),n),N.m('MULTIPLY',N.m('SUBTRACT',m[0],.5),.22)),.50,.64)
        c=N.mix(N.rng(b[1],.15,.8),col(.016,.0165,.0165),col(.112,.108,.094));c=N.mix(N.rng(n2,.35,.7,0,.6),c,col(.050,.058,.052))
        li=N.m('MULTIPLY',N.rng(N.noise(ob,sc*2.3,4,.7),.62,.70),N.rng(b[0],.35,.6));c=N.mix(N.m('MULTIPLY',li,.55),c,col(.085,.115,.098));c=N.mix(ms,c,N.mix(N.rng(m[1],.15,.8),col(.012,.030,.010),col(.085,.155,.045)))
        ht=fm(N,ms,b[0],N.m('ADD',.45,m[0]));bp=N.n('ShaderNodeBump',{'Strength':.95,'Distance':bump,'Height':ht}).outputs[0]
        wet=N.rng(N.noise(ob,sc*.8,3),.50,.62);R_=N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':fm(N,ms,N.rng(wet,0,1,.62,.30),.92),'Coat Weight':N.m('MULTIPLY',wet,N.rng(ms,0,1,.55,0)),'Coat Roughness':.10,'Normal':bp}).outputs[0]
        R_=gdots(N,R_,ob,ms,.9)
        if not disp:return R_
        rg=N.noise(N.n('ShaderNodeMapping',{'Vector':ob,'Scale':(1,1,.16)}).outputs[0],rf,6,.66);hh=N.m('ADD',N.m('MULTIPLY',ht,.6),N.m('MULTIPLY',rg,1.1));return R_,N.n('ShaderNodeDisplacement',{'Height':hh,'Midlevel':.85,'Scale':disp}).outputs[0]
    return f
def rock(sc,moss=1.):
    def f(N):
        ge=N.n('ShaderNodeNewGeometry');po=ge.outputs['Position'];nz_=N.n('ShaderNodeSeparateXYZ',{0:ge.outputs['Normal']}).outputs[2];S=lambda k:N.n('ShaderNodeVectorMath',{0:po,'Scale':k},operation='SCALE').outputs[0]
        r=tex(N,'Rock_H_Alb_Rgh',S(sc),True);m=tex(N,'Moss_H_Alb_Rgh',S(sc*2.6),True);n=N.noise(po,sc*1.6,7,.62);n2=N.noise(po,sc*9.,5,.65)
        ms=N.rng(N.m('ADD',N.m('ADD',N.m('MULTIPLY',nz_,.34),n),N.m('MULTIPLY',N.m('SUBTRACT',m[0],.5),.28)),.56,.74,0,moss)
        c=N.mix(N.rng(r[1],.1,.85),col(.020,.024,.028),col(.150,.160,.165));c=N.mix(N.rng(n2,.4,.7,0,.5),c,col(.035,.045,.045));c=N.mix(ms,c,N.mix(N.rng(m[1],.15,.8),col(.012,.030,.010),col(.080,.150,.045)))
        bp=N.n('ShaderNodeBump',{'Strength':.95,'Distance':.05/sc,'Height':fm(N,ms,r[0],N.m('ADD',.3,N.m('MULTIPLY',m[0],.6)))}).outputs[0];wet=N.rng(N.noise(N.n('ShaderNodeMapping',{'Vector':po,'Scale':(1,1,.2)}).outputs[0],sc*1.4,4),.44,.58)
        return gdots(N,N.n('ShaderNodeBsdfPrincipled',{'Base Color':c,'Roughness':fm(N,ms,N.rng(wet,0,1,.58,.18),.92),'Coat Weight':N.m('MULTIPLY',wet,N.rng(ms,0,1,.7,0)),'Coat Roughness':.08,'Normal':bp}).outputs[0],po,ms)
    return f
def newmat(n,like):m=bpy.data.materials[like].copy();m.name=n;return m
def fogtone(rgb):
    """안개색을 초안 합본의 깊은 청록으로"""
    g=bpy.data.node_groups['JUNGLE_FOG'];o=[n for n in g.nodes if n.type=='GROUP_OUTPUT'][0];src=o.inputs['FogColor'].links[0].from_socket;q=g.nodes.new('ShaderNodeVectorMath');q.operation='MULTIPLY';q.label='BQTONE';to=[l.to_socket for l in g.links if l.from_socket==src]
    for x in to:g.links.new(q.outputs[0],x)
    g.links.new(src,q.inputs[0]);q.inputs[1].default_value=rgb
def nolightmesh():
    """발광 재질을 광원 목록에서 뺀다. 빛은 BQ_Glow*·Bloom·Amber 실제 광원이 준다. 안 빼면 잎 수백만 면이 광원이 되어 40배 느려진다"""
    for m in bpy.data.materials:m.cycles.emission_sampling='NONE'
def fogoff():
    """안개를 표면에서 뺀다. 같은 식을 air.fogmix 가 깊이로 다시 입힌다 (디노이저가 무늬를 뭉개지 않게)"""
    if os.environ.get('BQFOG','0')!='0':return
    g=bpy.data.node_groups['JUNGLE_FOG'];n=[l.to_node for l in g.links if l.from_node.type=='LIGHT_PATH'][0]
    for i in n.inputs[:2]:
        for l in list(i.links):g.links.remove(l)
        i.default_value=0.
    print('BQ fog off',flush=True)
def water(m,op,strand):
    """폭포: 가닥 수를 줄이고 옅게, 잘게 부서지는 결을 더해 머리카락 같은 줄을 없앤다"""
    nt=m.node_tree;N=NT(nt);mx=[n for n in nt.nodes if n.type=='MIX_SHADER' and any(i.is_linked and i.links[0].from_node.type=='BSDF_TRANSPARENT' for i in n.inputs[1:])][0];src=mx.inputs[0].links[0].from_socket;po=N.n('ShaderNodeNewGeometry').outputs['Position'];x=N.n('ShaderNodeSeparateXYZ',{0:po}).outputs;tm=[n for n in nt.nodes if n.type=='VALUE'][0].outputs[0]
    v1=N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',x[0],7.),1:N.m('MULTIPLY',x[1],7.),2:N.m('ADD',N.m('MULTIPLY',x[2],1.3),N.m('MULTIPLY',tm,9.))}).outputs[0];v2=N.n('ShaderNodeCombineXYZ',{0:N.m('MULTIPLY',x[0],26.),1:N.m('MULTIPLY',x[1],26.),2:N.m('ADD',N.m('MULTIPLY',x[2],5.),N.m('MULTIPLY',tm,34.))}).outputs[0]
    k=N.m('MULTIPLY',N.rng(N.noise(v1,1.,5,.65),.36,.66,.12,1.),N.rng(N.noise(v2,1.,4,.7),.34,.62,.35,1.));nt.links.new(N.m('MULTIPLY',N.m('MULTIPLY',src,k),op),mx.inputs[0])
    for o in bpy.data.objects:
        if 'Strand' in o.name and o.name.startswith(('Waterfall_','POV_Fall')) and int(o.name[-2:])%strand:o.hide_render=True
        if o.name.startswith('POV_FallDrops'):o.hide_render=True
def materials(fog=1.):
    D=bpy.data.materials
    if 'BQ_BarkBig' in D:return
    newmat('BQ_BarkBig','MAT_Bark_Wet');newmat('BQ_BarkTrunk','MAT_Bark_Wet');newmat('BQ_BarkGiant','MAT_Bark_Wet');newmat('BQ_Tree','MAT_Leaf_Broad')
    T={'MAT_Leaf_Broad':leaf((.010,.034,.020),(.028,.078,.042),glow=.86),'MAT_Leaf_Dark':leaf((.008,.027,.020),(.020,.060,.038),glow=.84,wet=.8),'MAT_Fern':leaf((.011,.038,.020),(.032,.088,.042),'LeafStrap',.40,.44,.35,.90,.6),'MAT_Palm':leaf((.010,.035,.022),(.026,.076,.044),'LeafStrap',.36,.36,.7,.90,.6),'MAT_CanopyLeaf':leaf((.010,.030,.018),(.026,.066,.034),tr=.40,wet=.35,glow=.95,gl=.7),'BQ_Tree':leaf((.010,.036,.022),(.029,.080,.046),glow=.72,wet=.8,gl=1.2),
       'MAT_Bark_Wet':bark(5.,.006),'BQ_BarkBig':bark(1.5,.022),'BQ_BarkTrunk':bark(1.7,.018,.055),'BQ_BarkGiant':bark(.75,.05,.26,3.4),'MAT_WetRock_Moss':rock(.75),'MAT_WetRock_Far':rock(.30,.9),'POV_BoulderRock':rock(.9)}
    for n,f in T.items():
        if n in D:rebuild(D[n],f,fog)
SLOT={'UE_Bark':'BQ_BarkBig','UE_Leaf':'MAT_Leaf_Broad','UE_Broad':'BQ_Tree','UE_Fern':'MAT_Fern','UE_Palm':'MAT_Palm','UE_Canopy':'MAT_CanopyLeaf'}
_M={}
def mesh(n,barkm='BQ_BarkBig'):
    if n in _M:return _M[n]
    a=set(bpy.data.objects);bpy.ops.wm.fbx_import(filepath=MS+n+'.fbx');o=[x for x in bpy.data.objects if x not in a and x.type=='MESH'][0];me=o.data;me.transform(o.matrix_world);me.name='BQ_'+n
    for i,m in enumerate(list(me.materials)):me.materials[i]=bpy.data.materials[SLOT.get(m.name.split('.')[0],barkm) if m else barkm]
    if me.uv_layers:me.uv_layers[0].name='UVMap'
    for x in [x for x in bpy.data.objects if x not in a]:bpy.data.objects.remove(x)
    v=np.empty(len(me.vertices)*3,'f');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);print('MESHIN',n,len(me.polygons),v.min(0).round(2),v.max(0).round(2),[m.name for m in me.materials],flush=True);_M[n]=me;return me
def put(c,n,p,s,yaw=0.,tilt=(0,0),name=None):
    o=bpy.data.objects.new(name or 'BQ_'+n,mesh(n));c.objects.link(o);o.location=Vector([float(x) for x in p]);o.rotation_euler=(tilt[0],tilt[1],yaw);o.scale=(s,s,s);return o
def sub(o,k):m=o.modifiers.new('BQ_Sub','SUBSURF');m.subdivision_type='SIMPLE';m.levels=m.render_levels=k
def light(c,n,ty,p,to,e,rgb,size=1.):
    L=bpy.data.lights.new(n,ty);L.energy=e;L.color=rgb
    if ty=='AREA':L.size=size
    elif ty=='SUN':L.angle=size
    else:L.shadow_soft_size=size
    o=bpy.data.objects.new(n,L);c.objects.link(o);o.location=Vector([float(x) for x in p])
    if to is not None:o.rotation_euler=(Vector([float(x) for x in to])-o.location).to_track_quat('-Z','Y').to_euler()
    return o
def fungi(c,B,n,seed,smin=.012,smax=.035):
    """바위·줄기에 붙은 작은 발광 버섯 무리와 그 빛. B=(위치,법선)"""
    r=np.random.default_rng(seed);from jlib_src import MB,BALL,tube
    if 'BQ_Glow0' not in bpy.data.materials:
        for k,cc in enumerate(((.03,.80,.72),(.34,.18,1.))):
            m=bpy.data.materials.new('BQ_Glow%d'%k);m.use_nodes=True;m.node_tree.nodes.clear();N=NT(m.node_tree);lw=N.n('ShaderNodeLayerWeight',{0:.4}).outputs['Facing'];e=N.n('ShaderNodeEmission',{0:col(*cc),1:N.rng(lw,0,1,.8,2.6)});d=N.n('ShaderNodeBsdfPrincipled',{'Base Color':col(.10,.16,.17),'Roughness':.3});a=N.n('ShaderNodeAddShader',{0:e.outputs[0],1:d.outputs[0]});m.node_tree.links.new(a.outputs[0],N.n('ShaderNodeOutputMaterial').inputs[0])
    for i in range(n):
        j=r.integers(len(B[0]));p,nn=B[0][j],B[1][j];mb=MB();k=int(r.integers(2,4)*4);t1=nz(np.cross(nn,[.3,.2,1.]));t2=np.cross(nn,t1)
        for q in range(k):
            s=r.uniform(smin,smax);o=p+t1*r.normal(0,.07)+t2*r.normal(0,.07);V=BALL*s*np.array([1.,1,.42]);mb.grids(V+o+nn*s*.9+[0,0,s*.5],np.zeros((5,5,2)))
        ob=bpy.data.objects.new('BQ_Fungi_%03d'%i,mb.mesh('BQ_Fungi',[bpy.data.materials['BQ_Glow%d'%(r.random()<.28)]]));c.objects.link(ob)
        if i%2==0:light(c,'BQ_FungiL_%03d'%i,'POINT',p+nn*.10,None,.35,(.06,.75,.80) if r.random()<.72 else (.34,.24,1.),.05)
def body_points(names,zmin=-9,facing=None):
    A,B_=[],[]
    for n in names:
        o=bpy.data.objects[n];me=o.data;v=np.empty(len(me.vertices)*3,'f');me.vertices.foreach_get('co',v);k=np.empty(len(me.vertices)*3,'f');me.vertex_normals.foreach_get('vector',k);M=np.array(o.matrix_world);v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3];k=nz(k.reshape(-1,3)@M[:3,:3].T);f=nz(np.array([0,-CAMD,0])-v);s=np.sign((k*f).sum(-1).mean()) or 1.;k=k*s;ok=((k*f).sum(-1)>.15)&(v[:,2]>zmin);A.append(v[ok]);B_.append(k[ok])
    return np.concatenate(A),np.concatenate(B_)
def litter(c,B,n,seed):
    """바닥 낙엽과 잔가지: 한 메시"""
    from jlib_src import MB,leaves,tube,o_broad
    r=np.random.default_rng(seed);up=B[1][:,2]>.45;I=r.choice(np.flatnonzero(up),n);p=B[0][I];nn=B[1][I];a=r.uniform(0,6.28,n);D=np.stack([np.cos(a),np.sin(a),0*a],-1);D=nz(D-nn*(D*nn).sum(-1)[:,None]+nn*r.uniform(0,.3,(n,1)));mb=MB();leaves(mb,p+nn*.008,D,nn+r.normal(0,.3,(n,3)),r.uniform(.05,.15,n),r.uniform(.022,.055,n),7,5,r.uniform(-.2,.4,n),.45,o_broad,wave=.05)
    for j in range(n//7):
        q=B[0][r.choice(np.flatnonzero(up))];b=r.uniform(0,6.28);l=r.uniform(.12,.5);d=np.array([math.cos(b),math.sin(b),r.uniform(-.1,.15)]);t=np.linspace(-.5,.5,9)[:,None];tube(mb,q+[0,0,.02]+d*l*t+r.normal(0,.008,(9,3)),np.linspace(.007,.003,9),6,1)
    me=mb.mesh('BQ_Litter',[bpy.data.materials['BQ_DeadLeaf'],bpy.data.materials['MAT_Bark_Wet']]);o=bpy.data.objects.new('BQ_Litter',me);c.objects.link(o);return o
def deadmat():newmat('BQ_DeadLeaf','MAT_Leaf_Broad');rebuild(bpy.data.materials['BQ_DeadLeaf'],leaf((.030,.024,.014),(.105,.070,.032),tr=.25,rough=.45,wet=.9,glow=2.),1.)
def bloom():
    m=bpy.data.materials.get('MAT_Bloom_Halo')
    for n in (m.node_tree.nodes if m else []):
        if n.type=='EMISSION' and n.inputs[1].is_linked:q=n.inputs[1].links[0].from_node;q.inputs[1].default_value=.22
    for l in bpy.data.lights:
        if 'Bloom' in l.name:l.energy*=2.
# ------------------------------------------------ 호박색 광원: 3인칭·1인칭 공용, 세트 월드 좌표에 고정 (lights.csv 와 같은 값)
GLOW={'0':0,'1':1}.get(os.environ.get('GLOW',''));AMBC=(1.,.40,.15)
KEYC=(1.,.556,.378)   # warm_key.csv 권장 색 1.80/1.00/0.68, 방향 (-.90,-.40,+.15)
AMB=dict(key=((-2.61,-1.16,.44),(0,0,0),16.),mid=((-2.9,3.0,1.9),(-1.5,5.6,-.9),110.),shaft=((-5.6,4.2,7.2),(-1.5,5.6,-1.2),5200.),back=((-2.5,2.6,1.5),(-.7,.9,.35),70.),pods=((-1.50,4.8,.62,26.),(-2.95,7.0,1.0,44.),(-2.2,3.1,1.25,22.),(-4.4,5.6,.4,34.)))
if os.environ.get('RIM'):AMB['pods']+=((.42,3.25,.30,14.),(.96,5.7,.25,24.))   # f210-300 카메라 방향 왼쪽에 보이는 호박 광원
# 3인칭 꽃등 배치 (검수 04:03): 수를 줄이고 대부분 은은하게, 몇 송이만 밝게. 배우 머리가 머무는 자리(판 x 1230~2010, 2580~2960)를 비우고 좌우로 모은다
#        판 u 범위, v 범위, 깊이 y 범위, 은은한 송이 수, 밝은 송이 (u,v,y)
AMBSET=(((690,1130),(240,500),(4.2,5.6),8,((800,350,4.8),(1050,455,5.2))),((370,560),(210,390),(6.4,7.4),4,((470,320,7.0),)),((2065,2330),(250,480),(3.1,3.9),6,((2130,420,3.4),)),((2130,2510),(300,560),(5.2,6.3),8,((2395,500,5.7),(2215,330,5.5))))
def uvy(u,v,y):return np.array([(u-1632)/3744.85*(y+2.3),y,(648-v)/3744.85*(y+2.3)])
def amber_t(c,k,ME,r):
    from jlib_src import MB,BALL,tube
    D=bpy.data;n=0;lv={}
    def lev(j,g):
        """송이 밝기 g (심지 최대값이 주황으로 남는 범위)"""
        g=round(g,2)
        if (j,g) in lv:return lv[j,g]
        me,h=ME[j];q=me.copy();q.name='BQ_AmberBloom'
        for a_,m in enumerate(list(q.materials)):
            if 'Bloom' not in m.name:continue
            m=m.copy();q.materials[a_]=m
            for x in list(m.node_tree.nodes):
                if x.type!='EMISSION':continue
                i=x.inputs[1]
                if i.is_linked:f=i.links[0].from_socket;t=m.node_tree.nodes.new('ShaderNodeMath');t.operation='MULTIPLY';t.inputs[1].default_value=g;m.node_tree.links.new(f,t.inputs[0]);m.node_tree.links.new(t.outputs[0],i)
                else:i.default_value*=g
        lv[j,g]=(q,h);return lv[j,g]
    for i,(U,V,Y,nd,br) in enumerate(AMBSET):
        mb=MB();P=[(uvy(*b),float(r.uniform(.23,.28)),b) for b in br];uv=[b[:2] for b in br];t_=0
        while len(P)<nd+len(br) and t_<4000:
            t_+=1;u,v,y=r.uniform(*U),V[0]+(V[1]-V[0])*r.beta(1.3,1.1),r.uniform(*Y)
            if min((np.hypot(u-a_,1.3*(v-b_)) for a_,b_ in uv),default=999)<62:continue
            uv.append((u,v));P.append((uvy(u,v,y),float(r.choice([.07,.11,.16,.21],p=[.3,.3,.25,.15])),None))
        for j,(en,g,b) in enumerate(P):
            top=np.array([en[0]+r.normal(0,.05),en[1]+r.normal(0,.05),.20*(en[1]+2.3)+r.uniform(0,.35)]);h=np.linspace(0,1,20)[:,None];sw=r.normal(0,.06,3)*[1,1,0];tube(mb,top+(en-top)*h+sw*np.sin(np.pi*h)+.35*sw[[1,0,2]]*np.sin(2*np.pi*h)+r.normal(0,.0025,(20,3))*np.sin(np.pi*h),np.linspace(.0058,.0026,20)*r.uniform(.7,1.15),6,1)
            me,hh=lev(int(r.integers(3)),g);ob=D.objects.new('BQ_AmberBloom_%02d_%02d'%(i,j),me);c.objects.link(ob);ob.location=en;ob.rotation_euler=(math.pi+r.normal(0,.30),r.normal(0,.30),r.uniform(0,6.28));t=(r.uniform(.25,.32) if b else r.uniform(.13,.24))/hh;ob.scale=(t,)*3;n+=1
            if b:light(c,'BQ_AmberPodL_%d_%d'%(i,j),'POINT',(en[0],en[1]-.05,en[2]-.05),None,(en[1]+2.3)*1.9*k,AMBC,.07)      # 밝은 송이 둘레의 잎과 덩굴을 물들인다
        ob=D.objects.new('BQ_AmberVine_%d'%i,mb.mesh('BQ_AmberVine',[D.materials['MAT_Leaf_Dark'],D.materials['MAT_Bark_Wet']]));c.objects.link(ob)
    for i,(x,y,z,w) in enumerate(AMB['pods'][2:4]):light(c,'BQ_AmberPodL_off%d'%i,'POINT',(x,y,z-.02),None,w*k,AMBC,.16)      # 화면 밖 왼쪽 위 무리: 빛만 남긴다
    return n
def amber(c,k=1.):
    """세트에 원래 있던 발광 꽃과 같은 종의 호박색 변종이 수관에서 거꾸로 늘어진 무리"""
    from jlib_src import MB,tube
    D=bpy.data;r=np.random.default_rng(77);src=[D.objects.get(a) or D.objects.get(b) for a,b in (('AlienBloom_00','SRC_AlienBloom_0'),('AlienBloom_01','SRC_AlienBloom_1'),('AlienBloom_02','SRC_AlienBloom_2'))]
    def tint(m):
        if 'Bloom' not in m.name:return m
        q=D.materials.get('BQA_'+m.name)
        if q:return q
        q=m.copy();q.name='BQA_'+m.name;core='Core' in m.name
        for n in q.node_tree.nodes:
            if n.type=='EMISSION':
                n.inputs[0].default_value=col(1.,.42,.10) if core else col(1.,.27,.035)
                if not n.inputs[1].is_linked:n.inputs[1].default_value*=.8
            if n.type=='BSDF_PRINCIPLED':n.inputs['Base Color'].default_value=col(.55,.22,.05)
        return q
    ME=[]
    for o in src:
        me=o.data.copy();me.name='BQ_AmberBloom'
        for a,m in enumerate(list(me.materials)):me.materials[a]=tint(m)
        v=np.array([x.co[2] for x in me.vertices]);ME.append((me,float(np.ptp(v))))
    n=0;new=bool(os.environ.get('RIM'))
    if new:n=amber_t(c,k,ME,np.random.default_rng(int(os.environ.get('AMBSEED','5'))))
    for i,(x,y,z,w) in enumerate(() if new else AMB['pods']):
        mb=MB()
        for j in range(int(r.integers(11,17))):
            q=np.array([x,y,z])+np.append(r.normal(0,.21,2),0);l=float(r.uniform(.02,.80));top=q+[0,0,1.1];en=q+[0,0,.45-l];h=np.linspace(0,1,16)[:,None];sw=r.normal(0,.05,3)*[1,1,0];tube(mb,top+(en-top)*h+sw*np.sin(np.pi*h)+r.normal(0,.004,(16,3)),np.linspace(.0055,.0026,16),6,1)
            me,hh=ME[int(r.integers(3))];ob=D.objects.new('BQ_AmberBloom_%02d_%02d'%(i,j),me);c.objects.link(ob);ob.location=en;ob.rotation_euler=(math.pi+r.normal(0,.28),r.normal(0,.28),r.uniform(0,6.28));t=r.uniform(.13,.30)/hh;ob.scale=(t,)*3;n+=1
        ob=D.objects.new('BQ_AmberVine_%d'%i,mb.mesh('BQ_AmberVine',[D.materials['MAT_Leaf_Dark'],D.materials['MAT_Bark_Wet']]));c.objects.link(ob);light(c,'BQ_AmberPodL_%d'%i,'POINT',(x,y,z-.02),None,w*k,AMBC,.16)
    print('BQ amber',n,flush=True)
    p,to,e=AMB['key'];light(c,'BQ_AmberKey','AREA',p,to,e*k,KEYC,1.7)
    p,to,e=AMB['back'];light(c,'BQ_AmberBack','AREA',p,to,e*k,AMBC,.5)
    p,to,e=AMB['mid'];light(c,'BQ_AmberMid','AREA',p,to,e*k,AMBC,.7)
    p,to,e=AMB['shaft'];o=light(c,'BQ_AmberShaft','SPOT',p,to,e*k,AMBC,.25);o.data.spot_size=.62;o.data.spot_blend=.7
# ------------------------------------------------ 3인칭 세트
def jungle(fog=1.5):
    global FOG;FOG=fog;t0=time.time();fogtone((.17,.30,.36));fogoff();materials(fog);deadmat();s=bpy.context.scene;C={c.name:c for c in bpy.data.collections};D=bpy.data
    for o in s.objects:
        if o.name.startswith('Trunk'):o.data.materials[0]=D.materials['BQ_BarkTrunk'];sub(o,2)
    L=D.objects
    k=L['LGT_Moon_Key'];k.data.angle=.10;k.data.energy=6.5;k.data.color=(.36,.70,1.);k.location=(8,27,21);k.rotation_euler=(Vector((0,7,-.3))-k.location).to_track_quat('-Z','Y').to_euler()
    f=L['LGT_SkyFill_Front'];f.data.energy=.62;f.data.color=(.26,.62,1.)
    g=C['LIGHTS'];light(g,'BQ_SoftMoon','SUN',(5,14,22),(0,8,0),2.2,(.32,.68,1.),.7)
    light(g,'BQ_Back_L','AREA',P(-.10,.05,11.),P(.12,.62,7.),190,(.30,.70,1.),1.8);light(g,'BQ_Back_C','AREA',P(.40,-.05,12.5),P(.36,.55,8.),300,(.28,.68,1.),1.6);light(g,'BQ_Back_R','AREA',P(1.30,.0,11.5),P(1.05,.6,7.5),220,(.30,.70,1.),1.8)
    m=C['BG_03_CliffPlants'];r=np.random.default_rng(11)
    def tp(n,u,v,d,sc,yaw=None,tl=(0,0)):return put(m,n,P(u,v,d),sc,r.uniform(0,6.28) if yaw is None else yaw,tl)
    # 거목: 어두운 공백 자리에 깊이가 다른 기둥
    for n,u,d,sc,vb in(('Giant_1',.335,13.5,.42,1.16),('Giant_3',-.10,11.5,.36,1.25),('Giant_2',1.20,14.5,.45,1.12),('Giant_1',1.60,12.,.40,1.2),('Giant_2',.06,19.,.60,1.05),('Giant_3',.535,18.5,.34,1.0),('Giant_2',.86,17.,.40,1.02),('Giant_1',.60,27.,.55,.94),('Giant_3',1.02,24.,.62,.98),('Giant_2',.20,28.,.60,.95),('Giant_3',1.42,21.,.55,1.02)):
        o=put(C['BG_04_Canopy'],n,P(u,vb,d),sc,r.uniform(0,6.28),name='Trunk_BQ_%s_%02d'%(n,int(d)));o.data=o.data.copy() if o.data.users>99 else o.data
        for i_ in range(len(o.data.materials)):o.data.materials[i_]=D.materials['BQ_BarkGiant']
        sub(o,1);o.visible_shadow=sc<.35   # 뒤쪽 거목이 달빛을 다 막지 않게
    # 중경: 나무고사리, 넓은 잎, 토란잎
    for n,u,v,d,sc in(('TreeFern_1',.15,.93,12.5,.50),('TreeFern_1',.03,.88,10.,.40),('TreeFern_1',1.10,1.0,12.,.50),('TreeFern_1',1.38,.96,10.5,.42),('TreeFern_1',1.72,.98,11.,.45),('TreeFern_1',-.28,.95,10.5,.42),('TreeFern_1',.87,1.04,15.,.6)):tp(n,u,v,d,sc)
    for i in range(46):u=r.uniform(-.35,1.8);v=r.uniform(.90,1.14);d=r.uniform(6.2,10.);tp('Taro_%d'%r.integers(3),u,v,d,r.uniform(.11,.27)) if not .60<u<.76 else None
    for i in range(22):u=r.uniform(-.35,1.8);v=r.uniform(.90,1.10);d=r.uniform(8.,12.);tp('BigLeaf_%d'%r.integers(3),u,v,d,r.uniform(.28,.6),tl=(r.uniform(-.5,.3),r.uniform(-.4,.4))) if not .58<u<.78 else None
    B=body_points(['ROCK_BottomLeft','ROCK_BottomRight','ROCK_BottomFarLeft']);litter(m,B,1500,3)
    pass
    # 발광 꽃 후광은 줄인다: 빛은 실제 광원이 준다
    water(D.materials['MAT_Waterfall'],1.05,2);bloom();amber(C['BG_06_AlienGlow']);blooms()
    import forest;forest.jungle();forest.glowmode(GLOW);nolightmesh()
    print('BQ jungle',round(time.time()-t0,1),flush=True)

# ------------------------------------------------ 1인칭 세트 (같은 재질, 같은 식물). 배치는 같은 세계 좌표에서 만든 layout.json 을 쓴다
def pov(fog=1.):
    global FOG;FOG=fog;import json;t0=time.time();fogtone((.40,.60,.67));fogoff();materials(fog);deadmat();s=bpy.context.scene;C={c.name:c for c in bpy.data.collections};c=C['POV_04_Canopy'];p7=C['POV_07_Pathside'];n=0
    for o in json.load(open('E:/GreenScreen_3D/UEForest/Source/data/layout.json')):
        k=o['mesh'];p=o['p']
        if o['layer']=='near' or o.get('cliff') or o.get('noflash') or p[1]>40:continue
        if not k.startswith(('Giant','TreeFern','Taro','BigLeaf','Liana','FernPlant','PalmPlant','HangingMoss','FoliageMass','BroadClump')):continue
        if k.startswith('Giant') and abs(o['q'][0]**2+o['q'][3]**2-1)>.05 or (abs(p[0]+1.5)<8 and 5<p[1]<13.5 and p[2]<-.7 and not k.startswith('Giant')):continue   # 물길을 막는 쓰러진 거목과 그 위 식물은 뺀다
        if k.startswith(('FernPlant','PalmPlant','BroadClump','Taro','BigLeaf')) and p[1]>22:continue
        if k.startswith('FoliageMass') and p[2]<3.:continue
        try:me=mesh(k,'MAT_Bark_Wet' if k.startswith(('Liana','Bough')) else 'BQ_BarkBig')
        except Exception as e:print('BQ skip',k,repr(e)[:80]);continue
        ob=bpy.data.objects.new('BQ_'+k,me);(c if k.startswith(('Giant','Bough','Foliage','Liana','Hanging')) else p7).objects.link(ob);ob.rotation_mode='QUATERNION';ob.location=p;ob.rotation_quaternion=o['q'];S=o['s'];ob.scale=(S,)*3 if not isinstance(S,list) else S;n+=1
    for o in s.objects:
        if o.name.startswith(('POV_SideTree','POV_Trunk','POV_FallenGiant')):o.data.materials[0]=bpy.data.materials['BQ_BarkTrunk'];sub(o,3 if 'Side' in o.name else 2)
    for o in s.objects:
        if o.name.startswith('POV_BloomHalo'):o.hide_render=True
    water(bpy.data.materials['POV_Waterfall'],.80,3);bloom();amber(p7);blooms();G_=C['POV_05_AlienGlow'];K=[Vector(q) for q in ((-1.35,-2.7,.2),(-.9,-1.7,0),(-.52,-.75,-.24),(0,.4,.3),(.4,1.4,.88),(5,-1.2,-.72),(4.5,-.3,-.5),(4.06,.66,-.38),(3.2,1.8,-.45),(2.5,2.7,-.53))]   # 두 카메라가 지나는 길
    for o in s.objects:
        if o.type=='MESH' and any(m and m.name.startswith('MAT_Bloom') for m in o.data.materials):
            b=o.matrix_world@(sum((Vector(x) for x in o.bound_box),Vector())/8)
            if min((b-q).length for q in K)<1.5:o.hide_render=True;print('BQ hide',o.name,[round(x,2) for x in b])
    for o in s.objects:
        if o.type=='LIGHT' and 'Bloom' in o.name and min((o.matrix_world.translation-q).length for q in K)<2.4:
            o.data.animation_data_clear();o.data.energy*=.15;print('BQ dim',o.name,round(o.data.energy,2))
    import forest;forest.pov();forest.glowmode(GLOW);nolightmesh()
    print('BQ pov',n,round(time.time()-t0,1),flush=True)

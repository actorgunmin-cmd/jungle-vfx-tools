"""실제 우파루파 느낌의 재질 (민트). import axo_real; axo_real.apply()   -> 저장 안 함. Leap/v4/scripts/relight.py 의 노드 도우미 사용
매끈하고 젖은 반투명 피부, 옅은 색 얼룩, 혈색 비치는 아가미, 투명한 꼬리지느러미, 맑은 검은 눈. 돌기/자체발광 점 없음"""
import bpy,sys; sys.path.insert(0,'E:/GreenScreen_3D/Leap/v4/scripts'); import relight as RL; from relight import G,src
P=dict(sss=.085,wrinkle=.30,film=.17,mottle=.85,freckle=.60,inner=.012,blush=.55)
def bsdf(m): return next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
def skin(m,lid=False):
    g=G(m); b=bsdf(m); A=lambda n:g.attr(n).outputs['Factor']; rest=g.attr('rest').outputs['Vector'] ; mouth=A('mouth'); thin=A('thin'); dry=g.math('SUBTRACT',1.,mouth); old=src(b.inputs['Base Color']); bel=.25 if lid else g.ramp(A('glow'),.10,.90)
    def noise(sc,det=3.,ro=.5):
        n=g.new('ShaderNodeTexNoise'); g.L(rest,n.inputs['Vector']); n.inputs['Scale'].default_value=sc; n.inputs['Detail'].default_value=det; n.inputs['Roughness'].default_value=ro; return n.outputs[0]
    def voro(sc):
        n=g.new('ShaderNodeTexVoronoi'); g.L(rest,n.inputs['Vector']); n.inputs['Scale'].default_value=sc; return n
    # 색: 등은 깊은 민트, 옆은 맑은 민트, 턱과 배는 크림빛 민트. 얼룩은 경계 없이 옅게
    c=g.mix(g.ramp(noise(1.7),.30,.70),(.032,.250,.200),(.105,.470,.355)); c=g.mix(g.mul(g.ramp(noise(5.),.50,.75),P['mottle']),c,(.018,.130,.130))
    c=g.mix(g.mul(g.mul(g.ramp(noise(42.,2.),.57,.68),g.ramp(noise(4.3),.42,.62)),P['freckle']),c,(.012,.095,.095)); c=g.mix(g.mul(g.ramp(noise(75.,2.),.62,.70),.30),c,(.42,.66,.46))      # 아주 작은 색소, 등 쪽만
    c=g.mix(g.mul(g.ramp(noise(2.9,4.,.6),.46,.70),.34),c,(.20,.56,.36)); c=g.mix(g.mul(g.ramp(noise(12.,4.,.62),.48,.70),.46),c,(.030,.200,.185))
    c=g.mix(bel,c,g.mix(g.mul(g.ramp(noise(8.,4.,.6),.45,.70),.35),(.45,.63,.51),(.36,.58,.47))); sx=g.new('ShaderNodeSeparateXYZ'); g.L(rest,sx.inputs[0]); tl=g.mul(g.ramp(g.mul(sx.outputs[0],-1.),.02,.50),g.ramp(g.mul(sx.outputs[2],-1.),.40,.55)); c=g.mix(g.mul(g.mul(g.ramp(thin,.55,1.),g.mul(g.ramp(sx.outputs[0],-.60,-.25),g.math('SUBTRACT',1.,tl))),P['blush']),c,(.42,.24,.20))      # 혈색은 손발 끝만. 팔과 꼬리에 들어가면 민트와 섞여 갈색이 됨
    c=g.mix(g.mul(g.ramp(noise(58.,2.),.60,.68),g.mul(g.ramp(noise(3.7),.38,.62),.26)),c,(.26,.46,.40))      # 아주 옅은 밝은 잔점: 넓은 반사 아래에서만 느껴지게
    tail=g.mul(g.ramp(g.mul(sx.outputs[0],-1.),.02,.50),g.ramp(g.mul(sx.outputs[2],-1.),.40,.55)); c=g.mix(tail,c,g.mix(1.,c,(.56,.72,.80),'MULTIPLY'))      # 꼬리가 몸보다 밝게 뜨지 않게
    occ=g.ramp(g.ao(.30),.05,.80); c=g.mix(1.,c,g.mix(occ,(.34,.50,.60),(1,1,1)),'MULTIPLY'); g.feed(b.inputs['Base Color'],g.mix(mouth,c,old))
    # 속살 산란: 붉은 빛이 가장 멀리, 얇은 곳이 따뜻하게 비침
    g.feed(b.inputs['Subsurface Weight'],g.mul(dry,.12 if lid else 1.)); b.inputs['Subsurface Scale'].default_value=P['sss']; g.feed(b.inputs['Subsurface Radius'],g.mix(g.math('MAXIMUM',g.math('MAXIMUM',bel,tl),g.mul(g.ramp(thin,.15,.5),.8)),(.92,.62,.50),(.62,.62,.58)))      # 배 그늘에 붉은 산란만 남으면 갈색으로 보임
    b.inputs['IOR'].default_value=1.40
    # 젖은 막: 몸 형태를 따라 길게 흐르는 하이라이트. 잔주름은 아주 얕게
    h=g.add(g.mul(noise(9.,3.),.8),g.add(g.mul(noise(30.,2.),.30),g.mul(noise(110.,2.),.14))); bp=g.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=P['wrinkle']; bp.inputs['Distance'].default_value=.02; g.L(h,bp.inputs['Height']); g.L(bp.outputs[0],b.inputs['Normal'])
    b2=g.new('ShaderNodeBump'); b2.inputs['Strength'].default_value=P['film']; b2.inputs['Distance'].default_value=.02; g.L(g.add(noise(6.,2.),g.add(g.mul(noise(19.,2.),.35),g.mul(noise(64.,2.),.10))),b2.inputs['Height']); g.L(b2.outputs[0],b.inputs['Coat Normal'])
    wet=g.mul(g.ramp(noise(3.2,2.),.35,.65),g.add(.35,g.mul(g.ramp(noise(17.,3.),.38,.62),.65))); g.feed(b.inputs['Roughness'],g.add(.34,g.mul(g.math('SUBTRACT',1.,wet),.12))); g.feed(b.inputs['Coat Weight'],g.mul(g.add(.25,g.mul(dry,.75)),1.)); g.feed(b.inputs['Coat Roughness'],g.add(g.mul(g.ramp(noise(26.,3.),.45,.70),.10),g.add(.060,g.mul(g.math('SUBTRACT',1.,wet),.10)))); b.inputs['Coat IOR'].default_value=1.45
    g.feed(b.inputs['Emission Strength'],g.add(0.,0.) if lid else g.mul(g.mul(g.math('POWER',bel,1.5),occ),0. if lid else P['inner'])); g.feed(b.inputs['Emission Color'],(.55,1.,.75))
def gill(m):
    g=G(m); b=bsdf(m); t=next(n for n in m.node_tree.nodes if n.type=='BSDF_TRANSLUCENT'); a=g.attr('tip').outputs['Factor']
    g.feed(b.inputs['Base Color'],g.mix(g.ramp(a,.0,.95),(.62,.10,.11),(.92,.42,.38))); g.feed(t.inputs['Color'],g.mix(g.ramp(a,.0,.95),(.95,.20,.17),(1.,.58,.48))); g.feed(b.inputs['Emission Strength'],0.)
    for n in m.node_tree.nodes:
        if n.type=='MIX_SHADER' and any(l.from_node.type=='BSDF_TRANSLUCENT' for i in n.inputs for l in i.links) and not n.inputs[0].is_linked: n.inputs[0].default_value=.50
    g.feed(b.inputs['Roughness'],.30); g.feed(b.inputs['Coat Weight'],.8); b.inputs['Coat Roughness'].default_value=.07
def fin(m):
    import importlib.util as u; s=u.spec_from_file_location('cinema_v4','E:/GreenScreen_3D/Leap/v4/play/cinema.py'); C=u.module_from_spec(s); s.loader.exec_module(C); C.gills(m,'fin'); g=G(m); b=bsdf(m); g.feed(b.inputs['Emission Strength'],0.); g.feed(b.inputs['Coat Weight'],1.); b.inputs['Coat Roughness'].default_value=.06
    a=g.attr('edge').outputs['Factor']; al=g.attr('along').outputs['Factor']; rest=g.attr('rest').outputs['Vector']; n=g.new('ShaderNodeTexNoise'); g.L(rest,n.inputs['Vector']); n.inputs['Scale'].default_value=2.2
    ray=g.ramp(g.math('SINE',g.add(g.mul(al,95.),g.add(g.mul(a,2.2),g.mul(n.outputs[0],2.)))),-.6,1.); ray=g.mul(ray,g.ramp(a,.08,.35))      # 굵고 부드러운 줄기만, 촘촘한 줄은 그물처럼 보여 뺐다
    g.feed(b.inputs['Base Color'],g.mix(g.ramp(a,.05,.7),(.085,.33,.27),g.mix(ray,(.16,.36,.30),(.52,.62,.50)))); t=next(n for n in m.node_tree.nodes if n.type=='BSDF_TRANSLUCENT'); g.feed(t.inputs['Color'],g.mix(g.ramp(a,.1,.9),(.25,.62,.50),(.60,.72,.58)))
    mx=m.node_tree.nodes['Mix Shader.001']; g.feed(mx.inputs[0],g.add(g.mul(g.ramp(a,.0,.55,1.,0.),.62),g.add(.32,g.mul(ray,.30))))
def eye(m,base=RL.eyeball):
    base(m); b=bsdf(m); g=G(m); g.feed(b.inputs['Base Color'],g.mix(1.,src(b.inputs['Base Color']),(.22,.20,.20),'MULTIPLY')); g.feed(b.inputs['Emission Strength'],0.); b.inputs['Coat Weight'].default_value=1.; b.inputs['Coat Roughness'].default_value=.015
def gold(m,gem):
    for n in m.node_tree.nodes:
        if n.type!='BSDF_PRINCIPLED': continue
        for l in list(n.inputs['Emission Strength'].links): m.node_tree.links.remove(l)
        n.inputs['Emission Strength'].default_value=.05 if gem else 0.
        if gem: 
            for l in list(n.inputs['Roughness'].links): m.node_tree.links.remove(l)
            n.inputs['Roughness'].default_value=.04
        else:
            for k in('Base Color','Roughness'):
                for l in list(n.inputs[k].links): m.node_tree.links.remove(l)
            n.inputs['Base Color'].default_value=(.93,.60,.22,1); n.inputs['Metallic'].default_value=1.; n.inputs['Roughness'].default_value=.20
def apply():
    done=set()
    for o in bpy.context.scene.objects:
        if o.type!='MESH': continue
        cr=o.name.startswith(('Five-lobed','Hammered','Floating gold','Milgrain','Ocean glass','Heart cabochon'))
        if not(cr or o.name.startswith(('F_','Flight_Skin'))): continue
        for s in o.material_slots:
            m=s.material
            if not m or not m.use_nodes or m.name in done: continue
            done.add(m.name); k=o.name
            if cr: gold(m,k.startswith(('Ocean','Heart')))
            elif 'Skin' in k: skin(m)
            elif 'Eyelid' in k: skin(m,True)
            elif 'Eye_' in k: eye(m)
            elif 'Gill' in k: gill(m)
            elif 'Tail_Fin' in k: fin(m)
            else: RL.small(m)
    print('AXO_REAL',sorted(done))

def lid_line(m):
    """감은 눈 선만 어둡게. 원래 함수는 눈꺼풀 전체를 회색으로 눌러서 선 부분만 남김"""
    g=G(m); b=bsdf(m); k=[n for n in m.node_tree.nodes if n.type=='MIX_RGB' and n.inputs[0].is_linked and not n.inputs[2].is_linked and n.inputs[2].default_value[0]<.002]
    if not k: return
    a=g.ramp(src(k[0].inputs[0]),.42,.80); inv=g.math('SUBTRACT',1.,a); g.feed(b.inputs['Base Color'],g.mix(a,src(b.inputs['Base Color']),(.004,.020,.020)))
    for n in('Subsurface Weight','Coat Weight'): g.feed(b.inputs[n],g.mul(src(b.inputs[n]),inv))

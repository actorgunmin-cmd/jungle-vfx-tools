"""v5 3인칭 우파 룩: 젖은 민트 피부, 숲 반사, 긴 하이라이트. CINEMOD=beauty 로 render.py 가 부름. 저장 안 함
재질은 axo3p.py (1인칭 axo_real.py 에서 출발), 빛은 v4 cinema.py 의 방향을 물려받고 반사용 빛을 더함"""
import bpy,os,sys,json,numpy as np; from mathutils import Vector
H=os.path.dirname(os.path.abspath(__file__)); import cinema as C, axo3p as X; RL,lamp=C.RL,C.lamp
Q=dict(key=430.,moon=135.,rake=330.,fall=150.,edge=30.,fill=24.,top=50.,env=1.,amb=.075,catch=170.,bounce=7.,eyebig=1.13)      # 그늘은 숲의 어둠으로 떨어지게 채움빛을 크게 줄임
Q.update(json.loads(os.environ.get('BQ','{}')))
PUSH=dict(ACTOR_head={114:.18,115:.18,121:.18,122:.25,123:.25,124:.18,131:.12,132:.36,133:.28,134:.12},ACTOR_body={232:.08,233:.2,234:.38,235:.45,236:.6,237:.46,238:.26,239:.1})      # 발끝, 아가미, 꼬리가 배우 덩어리에 잠겨 검게 되는 프레임만 살짝 뒤로
def world():
    S=bpy.context.scene; T=S.world.node_tree; T.nodes.clear(); N=T.nodes.new; L=T.links.new
    o=N('ShaderNodeOutputWorld'); mx=N('ShaderNodeMixShader'); lp=N('ShaderNodeLightPath'); a=N('ShaderNodeBackground'); b=N('ShaderNodeBackground'); e=N('ShaderNodeTexEnvironment'); mp=N('ShaderNodeMapping'); tc=N('ShaderNodeTexCoord')
    e.image=bpy.data.images.load(H+'/forest_env.hdr'); a.inputs[0].default_value=(.07,.17,.24,1); a.inputs[1].default_value=Q['amb']; b.inputs[1].default_value=Q['env']; mp.inputs['Rotation'].default_value=(0,0,float(os.environ.get('ENVR','0')))
    L(tc.outputs['Generated'],mp.inputs[0]); L(mp.outputs[0],e.inputs[0]); L(e.outputs[0],b.inputs[0]); L(lp.outputs['Is Glossy Ray'],mx.inputs[0]); L(a.outputs[0],mx.inputs[1]); L(b.outputs[0],mx.inputs[2]); L(mx.outputs[0],o.inputs[0])
def apply(**over):
    S=bpy.context.scene; eye0=RL.eyeball; RL.skin=lambda m:X.skin(m,True); RL.eyeball=lambda m:X.eye(m,eye0); RL.lid_line=X.lid_line; C.skin=X.skin; C.gills=lambda m,k:X.gill(m) if k=='gill' else X.fin(m); C.animate=lambda *a:None
    C.apply(key=Q['key'],rake=Q['rake'],fall=Q['fall'],edge=Q['edge'],fill=Q['fill'],top=Q['top'],eye=0.,catch=Q['catch'],pink=over.get('pink',20.)); world()
    ob=S.objects; par=ob['CTRL_Lights']; eyes=bpy.data.collections['N_eyes']
    for o in ob:
        if o.type=='MESH' and o.name.startswith(('Five-lobed','Hammered','Floating gold','Milgrain','Ocean glass','Heart cabochon')):
            for s in o.material_slots:
                if s.material and s.material.use_nodes: X.gold(s.material,o.name.startswith(('Ocean','Heart')))
    for sd in 'LR':                                             # 눈을 조금 크게: 눈알과 눈꺼풀을 같은 중심에서 함께 키움
        q=ob['F_Eye_'+sd].data; v=np.empty(len(q.vertices)*3,'f'); q.vertices.foreach_get('co',v); v=v.reshape(-1,3); c0=(v.min(0)+v.max(0))/2
        for n in('F_Eye_','F_Eyelid_'): q=ob[n+sd].data; v=np.empty(len(q.vertices)*3,'f'); q.vertices.foreach_get('co',v); v=c0+(v.reshape(-1,3)-c0)*Q['eyebig']; q.vertices.foreach_set('co',v.ravel().astype('f')); q.update()
    lamp('Moon',Q['moon'],(.76,.90,1.12),(-2.6,-2.6,5.6),3.,par)      # 1인칭의 '부드러운 달빛'과 같은 빛: 민트를 맑게 보이게
    lamp('Bounce',Q['bounce'],(.14,.46,.58),(.4,-1.6,-5.),4.,par)
    for o in ob:                                                # 네모난 조명은 반사에 비치지 않게. 반사는 숲과 경계 부드러운 빛 띠(forest_env.hdr)가 맡음
        if o.type=='LIGHT' and o.name!='N_Catch': o.visible_glossy=False
    ob['N_Sun_amber'].data.color=(1.,.86,.82); ob['N_Sun_amber'].data.size=1.5; ob['N_Rake_amber'].data.color=(1.,.76,.62); rk_=[float(v) for v in os.environ.get('RAKE','1,1,1,1').split(',')]; L_=ob['N_Rake_amber'].data; L_.energy*=rk_[0]; L_.color=[c*k for c,k in zip(L_.color,rk_[1:])]      # 승인된 1인칭 색(맑은 민트, 크림 턱)이 나오도록 주황기를 덜어냄
    ob['N_Fill'].data.color=(.10,.36,.80); ob['N_Falls'].data.color=(.10,.56,.72); ob['N_Back_low'].data.color=(.10,.60,.66)
    for o in ob:
        if o.parent and o.parent.name=='CROWN_SOCKET': o.visible_glossy=False      # 젖은 이마에 왕관이 비쳐 분홍 긁힌 자국처럼 보이던 것
    cc=bpy.data.collections.new('CROWN_only'); [cc.objects.link(o) for o in ob if o.type=='MESH' and o.name.startswith(('Five-lobed','Hammered','Floating gold','Milgrain','Ocean glass','Heart cabochon'))]
    for n,e,c,l,z in(('Crown_key',150.,(1.,.90,.72),(-4.4,-3.8,3.6),2.2),('Crown_front',45.,(1.,.86,.66),(1.6,-6.,1.2),3.4)): q=lamp(n,e,c,l,z,par); q.light_linking.receiver_collection=cc      # 왕관 금색은 자기 빛을 비춰야 금으로 보임
    # 배우 자리에 카메라에 안 보이는 어두운 덩어리: 배우 쪽 역광과 반사가 실제로 가려져 얹은 느낌이 줄어듦 (Relight/track.csv 의 눈 위치를 따라감)
    T=np.loadtxt('E:/GreenScreen_3D/Relight/track.csv',delimiter=',',skiprows=1); dk=bpy.data.materials.new('ACTOR_DARK'); dk.use_nodes=True; p=next(n for n in dk.node_tree.nodes if n.type=='BSDF_PRINCIPLED'); p.inputs['Base Color'].default_value=(.022,.022,.030,1); p.inputs['Roughness'].default_value=.8
    for n,dx,dz,r in(('ACTOR_head',30.,0.,(1.5,1.4,2.0)),('ACTOR_body',60.,-640.,(3.0,2.0,4.6))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=1.); o=bpy.context.object; o.name=n; o.data.materials.append(dk); o.scale=r; o.visible_camera=False
        for f in range(S.frame_start-2,S.frame_end+2):
            t=T[min(max(f,0),len(T)-1)]; S.frame_set(f+1); c=par.matrix_world@RL.C0; d=c.y+RL.DIST; o.location=((t[3]+dx-960)*d/RL.FOC,c.y+r[1]+.55+6.*min(max((f-243)/5.,0.),1.)*(f<=259)+PUSH[n].get(f,0.),(540-t[4]+dz)*d/RL.FOC); o.keyframe_insert('location',frame=f+1)
    no=bpy.data.collections.new('NO_eyes')
    for o in eyes.objects: no.objects.link(o)
    for c in no.collection_objects: c.light_linking.link_state='EXCLUDE'
    for n in('N_Fill','N_Moon','N_Eye','N_Bounce','N_Sun_amber'): ob[n].light_linking.receiver_collection=no                          # 눈에는 작은 반사점과 숲만 비치게
    ob['N_Catch'].data.size=.8; ob['N_Catch'].data.color=(1.,.95,.88); S.cycles.sample_clamp_indirect=6.
    print('BEAUTY',Q,flush=True)

"""1인칭 본 렌더. blender -b POVset/POV.blend -P plates_P.py -- <A|B> <프레임 a:b:s|a,b> <spp> <pct>   (GLOW=0 배경 / GLOW=1 발광층)
실제로 움직이는 카메라, 프레임마다. 바람은 초안 pov_plates 와 같은 설정 + 새 식물·덩굴·빛 실은 포기마다 뿌리 축 진자.
결과 plates_P/<A|B>_<bg|emit>_####.npz : rgba(프리멀티, 장면 선형, 안개 없음) z(m) xyz. 뒤집지 않은 방향"""
import bpy,sys,os,time,math,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/work','E:/GreenScreen_3D/AE'];from exrparts import load
a=sys.argv[sys.argv.index('--')+1:];S=a[0];fr=[int(x) for x in a[1].split(',')] if ':' not in a[1] else list(range(*[int(x) for x in a[1].split(':')]));spp,pct=int(a[2]),int(a[3])
s=bpy.context.scene;r=s.render;cy=s.cycles;D=bpy.data;OUT=H+'/'+os.environ.get('OUTP','plates_P')+'/';os.makedirs(OUT,exist_ok=True);LY={'0':'bg','1':'emit'}.get(os.environ.get('GLOW',''),'all')
p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.get_devices()
for d in p.devices:d.use=d.type=='OPTIX'
cy.device='GPU';cy.samples=spp;cy.use_adaptive_sampling=True;cy.adaptive_threshold=float(os.environ.get('AT','.012'));cy.use_denoising=True;cy.denoiser='OPENIMAGEDENOISE';cy.denoising_use_gpu=True;cy.denoising_prefilter='ACCURATE';cy.denoising_input_passes='RGB_ALBEDO_NORMAL';cy.use_animated_seed=False;cy.max_bounces=5;cy.transparent_max_bounces=16
import forest_light;forest_light.stage(s)
for o in D.objects:
    if o.type=='LIGHT' and o.name.startswith(('Leaves | flash','Corsair')):o.hide_render=True
import develop;develop.pov(1.)
v=s.view_layers['POV_BG']
for c in v.layer_collection.children:
    c.indirect_only=False;c.exclude=c.name in('POV_NEAR','POV_SOURCE_ASSETS')
    for k in c.children:
        if k.name.startswith('POV_06'):k.exclude=True
for o in s.objects:
    if o.name.startswith(('POV_Fall0','POV_Fall1','POV_Fall2')):o.visible_camera=False   # 물줄기는 air.falls 가 그린다. 반사·조명에는 남긴다
for o in s.objects:
    if LY=='bg' and o.name.startswith(('BQ_GlowThreads','BQ_GlowVein','BQ_GlowAlgae')):o.visible_camera=False
for x in s.view_layers:x.use=x==v
bpy.context.window.view_layer=v
IDX=[int(i) for i in np.flatnonzero(np.loadtxt('E:/GreenScreen_3D/AE/events.csv',skiprows=1,delimiter=',')[:275,7])]
# 바람은 연속 시간 함수 하나로만 움직인다. 총성은 흔들림에 곱하지 않고 '밀림'을 더한다: 2~3프레임에 걸쳐 올라가 12프레임 이상 걸려 가라앉고, 멀수록 약하고 늦다
def push(i,d):
    r=0.
    for b in IDX:
        q=i-b-.7*d
        if 0<q<45:r+=(1-math.exp(-q/2.4))**2*math.exp(-q/10.)*math.sin(2*math.pi*q/40.)
    return r/(1+(d/2.2)**2)
FR=range(72,100) if S=='A' else range(260,288);SWAY=1.7;n=0
SP={.05:.026,.17:.050,.02:.017,.046:.017,.085:.036,.15:.036,-.03:-.020,.012:.008}      # 초안 바람 노드의 시간 배율을 느리게 (주기 2~4초)
for gn in('POV_WIND_Scatter','POV_WIND_Flutter'):
    g=D.node_groups[gn]
    for l in g.links:
        if l.from_node.type=='INPUT_SCENE_TIME' or 'SceneTime' in l.from_node.bl_idname:
            for q in l.to_node.inputs:
                if not q.is_linked and abs(q.default_value-.5)>1e-6:
                    k=min(SP,key=lambda v:abs(v-q.default_value));print('BQ 바람 속도',gn,round(q.default_value,4),'->',SP[k],flush=True);q.default_value=SP[k]
for o in D.objects:
    for m in o.modifiers:
        if m.type!='NODES' or not m.node_group or m.name not in('WindScatter','Wind'):continue
        for it in m.node_group.interface.items_tree:
            if it.item_type!='SOCKET' or it.in_out!='INPUT' or it.name not in('Sway','Bend','Tremble'):continue
            q=getattr(m.properties.inputs,it.identifier);q.value=q.value*(SWAY if it.name!='Tremble' else .55)
        n+=1
# 새로 놓은 것들: 길게 늘어진 것은 휘고(끝이 늦게 따라온다), 나머지는 뿌리 축으로 천천히 기운다. 주기 54~96프레임, 자리마다 위상이 다르다
import windgn
rng=np.random.default_rng(77);SW=[];c0=D.objects['CAM_POV_'+S];s.frame_set(FR[14]+1);cp=np.array(c0.matrix_world.translation);cf=-np.array(c0.matrix_world.to_3x3().col[2]);nb=0
for o in s.objects:
    if o.type!='MESH' or not o.name.startswith(('BQ_Tree','BQ_Taro','BQ_Big','BQ_Fern','BQ_Palm','BQ_Broad','BQ_Hanging','BQ_Foliage','BQ_Epi','BQ_GlowThreads','BQ_GlowFiddle','BQ_Amber')):continue
    x=np.array(o.matrix_basis.translation)
    if o.name.startswith('BQ_Amber') or abs(x).max()<1e-3:continue   # 호박 꽃은 아래에서 줄기와 한 몸으로, 월드 좌표 메시는 축이 없어 돌리지 않는다
    L=max(o.dimensions) or .5;hang=o.name.startswith(('BQ_Hanging','BQ_EpiMoss','BQ_GlowThreads','BQ_Amber'));v_=x-cp;d=float(np.linalg.norm(v_));ahead=float(v_@cf)
    if hang and not o.name.startswith('BQ_AmberBloom') and ahead>0 and L/max(ahead,.5)*1493>110 and len(o.data.vertices)>3 and abs(x).max()>1e-3:windgn.bend(o,rng,.075);nb+=1;am=.012
    else:am=(.040 if hang else .026)*rng.uniform(.7,1.2)*min(1.,.8/L+.35)
    w=2*math.pi/(min(96.,max(54.,88.*math.sqrt(max(L,.15))))*rng.uniform(.88,1.15));u=v_[:2]/(np.linalg.norm(v_[:2])+1e-6);SW.append((o,o.matrix_basis.copy(),am,w,.9*x[0]+.6*x[1]+rng.uniform(-.7,.7),rng.uniform(0,6.28),d,(u if hang else -u)))
from mathutils import Matrix
def pose(i):
    for o,M,am,w,ph,q,d,u in SW:
        k=.055*push(i,d);ax=am*(math.sin(w*i+ph)+.26*math.sin(2.1*w*i+q))+k*u[1];ay=am*(.75*math.sin(.87*w*i+ph*1.3+1.)+.24*math.sin(2.3*w*i+q*2))-k*u[0];t=Matrix.Translation(M.translation);o.matrix_basis=t@Matrix.Rotation(ax,4,'X')@Matrix.Rotation(ay,4,'Y')@t.inverted()@M
print('BQ 휘는 것',nb,flush=True);import windgn2;windgn2.amber([o for o in s.objects if o.type=='MESH' and o.name.startswith('BQ_Amber')],2*math.pi/78.,2*math.pi/37.)
print('BQ wind',n,'새 물체',len(SW),flush=True)
c=D.objects['CAM_POV_'+S];s.camera=c;c.data.dof.use_dof=True;c.data.dof.focus_distance=.91;c.data.dof.aperture_fstop=float(os.environ.get('FA','22'))
r.resolution_x,r.resolution_y,r.resolution_percentage=1920,1080,pct;r.use_motion_blur=False;r.film_transparent=True;v.use_pass_z=True;r.use_compositing=False;r.use_persistent_data=True;im=r.image_settings;im.media_type='MULTI_LAYER_IMAGE';im.file_format='OPEN_EXR_MULTILAYER';im.color_depth='16';im.exr_codec='ZIP'
HD=os.environ.get('HEAD')      # 고친 1인칭 카메라 파일. 배치·바람은 옛 카메라로 그대로 만들고(다른 프레임과 같은 숲) 촬영만 새 시점으로 한다
if HD:
    from mathutils import Matrix as Mx
    HM={int(r[0]):r[1:].reshape(4,4) for r in np.loadtxt('E:/GreenScreen_3D/AE/'+HD,delimiter=',')};M0=c.matrix_world.copy();c.animation_data_clear();c.parent=None
    for k in list(c.constraints):c.constraints.remove(k)
def newcam(i):
    if not HD:return
    c.matrix_world=Mx(HM[i].tolist());bpy.context.view_layer.update();print('BQ 새 카메라',i,'차이',float(np.abs(np.array(c.matrix_world)[:3]-HM[i][:3]).max()),flush=True)
for i in fr:
    fn=OUT+'%s_%s_%04d.npz'%(S,LY,i)
    if os.path.exists(fn):continue
    t=time.time();s.frame_set(i+1);pose(i);newcam(i);tmp=OUT+'tmp_%s_%s_%04d.exr'%(S,LY,i);r.filepath=tmp;bpy.ops.render.render(write_still=True,layer=v.name);rgba,z=load(tmp);np.savez(fn[:-4]+'.part.npz',rgba=rgba,z=z,cam=np.array(c.matrix_world),lens=c.data.lens);os.replace(fn[:-4]+'.part.npz',fn);os.remove(tmp);print('SHOT',S,LY,i,rgba.shape,round(time.time()-t,1),flush=True)

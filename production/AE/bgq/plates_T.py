"""3인칭 본 렌더. blender -b Jungle/Jungle_Canopy_Set.blend -P plates_T.py -- <작업> <프레임 a:b:s|a,b> <spp> <pct>
작업  far  : 바위·먼 숲·줄기 (와이드 스틸 1장, 불투명)          plant : 절벽 식물·발광 (와이드 스틸 1장 + 포기 번호)
      mid  : 수관·덩굴·호박 꽃 (와이드 스틸 1장 + 포기 번호)     falls : 폭포 (와이드, 물이 흐르는 프레임열)
      leaves: 배우 앞뒤 근경 잎 (추적 카메라, 매 프레임, 바람은 초안 plates3 와 같은 수식)
원본 blend 는 저장하지 않는다. 결과 plates_T/<작업>_####.npz : rgba(프리멀티, 장면 선형) z(m) [idx roots]"""
import bpy,sys,os,time,math,numpy as np
from mathutils import Vector
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/work'];from exrparts import parts
a=sys.argv[sys.argv.index('--')+1:];JOB=a[0].split(',');fr=[int(x) for x in a[1].split(',')] if ':' not in a[1] else list(range(*[int(x) for x in a[1].split(':')]));spp,pct=int(a[2]),int(a[3])
s=bpy.context.scene;r=s.render;cy=s.cycles;D=bpy.data;OUT=H+'/'+os.environ.get('OUT','plates_T')+'/';os.makedirs(OUT,exist_ok=True)
p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='OPTIX';p.get_devices()
for d in p.devices:d.use=d.type=='OPTIX'
cy.device='GPU';cy.samples=spp;cy.use_adaptive_sampling=True;cy.adaptive_threshold=.008;cy.use_denoising=True;cy.denoiser='OPENIMAGEDENOISE';cy.denoising_use_gpu=True;cy.denoising_prefilter='ACCURATE';cy.denoising_input_passes='RGB_ALBEDO_NORMAL';cy.use_animated_seed=False;cy.max_bounces=6;cy.transparent_max_bounces=24
import develop;develop.jungle(float(os.environ.get('FOG','.95')))
v=s.view_layers['BG']
for x in s.view_layers:x.use=x==v
bpy.context.window.view_layer=v
G={}
for o in s.objects:
    if o.type not in('MESH','CURVE'):continue
    g=o.users_collection[0].name if o.users_collection else '';n=o.name
    G[o]='fall' if n.startswith('Waterfall_') else 'far' if (g.startswith(('BG_01','BG_02')) and n.startswith('ROCK')) or n.startswith('Trunk') else 'plant' if g.startswith(('BG_01','BG_02')) else 'plant' if g.startswith(('BG_03','BG_06')) and not n.startswith('BQ_Amber') else 'mid' if g.startswith(('BG_04','BG_05')) or n.startswith('BQ_Amber') else 'mist' if g.startswith('BG_07') else 'leaf' if g.startswith('LV') else 'x'
top={c.name:c for c in v.layer_collection.children};GL=os.environ.get('GLOW','')
import collections;print('BQ 층',collections.Counter(G.values()),collections.Counter(o.name[:9] for o,k in G.items() if k=='plant').most_common(12),flush=True)
r.film_transparent=True;v.use_pass_z=True;r.use_compositing=False;im=r.image_settings;im.media_type='MULTI_LAYER_IMAGE';im.file_format='OPEN_EXR_MULTILAYER';im.color_depth='32';im.exr_codec='ZIP';r.resolution_percentage=pct
def wind():
    """근경 잎 바람: AE/early/third_plates.py 의 식을 옮김. 잎마다 주기·위상이 다르고 뿌리는 고정"""
    rng=np.random.default_rng(31);n=0
    for o,k in G.items():
        if k!='leaf' or o.name.startswith(('FG_Twig','FG_Drip')):continue
        if o.animation_data:
            for d in list(o.animation_data.drivers):o.animation_data.drivers.remove(d)
        am=.045*rng.uniform(.65,1.25);w=rng.uniform(.09,.16);x=o.matrix_world.translation
        for ax in(0,1):
            b=o.rotation_euler[ax];ph=.55*x[0]+.3*x[2]+rng.uniform(-1.1,1.1);d=o.driver_add('rotation_euler',ax).driver;d.expression='%.5f+%.5f*sin(frame*%.4f+%.2f)+%.5f*sin(frame*%.4f+%.2f)*(1+.6*sin(frame*.031+%.2f))'%(b,am*rng.uniform(.7,1),w,ph,am*.38,w*2.6,ph*2.3+1,ph)
        n+=1
    print('BQ wind',n,flush=True)
cur=None
def setup(J):
    global cur
    for n,c in top.items():c.exclude=n not in ({'LEAVES_HERO','LIGHTS','CAMERAS'} if J=='leaves' else {'BG_SET','LIGHTS','CAMERAS'})
    see={'far':('far',),'plant':('plant',),'mid':('mid',),'falls':('fall',),'leaves':('leaf',)}[J];hold={'plant':('far',),'mid':('far',),'falls':('far',)}.get(J,())
    for o,k in G.items():
        o.visible_camera=k in see or k in hold;o.is_holdout=k in hold
        if GL=='0' and o.name.startswith(('BQ_GlowThreads','BQ_GlowVein')):o.visible_camera=False   # 발광 실·맥은 발광층에만
        if k=='mist':o.hide_render=True
    c=D.objects['CAM_TRACK_360' if J=='leaves' else 'CAM_PLATE_WIDE'];s.camera=c;c.data.dof.aperture_fstop=float(os.environ.get('FT','56'))
    r.resolution_x,r.resolution_y=(1920,1080) if J=='leaves' else (4128,1512);r.use_motion_blur=J in('leaves','falls');r.motion_blur_shutter=.42;v.use_pass_object_index=J in('plant','mid');r.use_persistent_data=J in('leaves','falls')
    if J=='leaves':wind()
    cur=J
from bpy_extras.object_utils import world_to_camera_view as wv
for J in JOB:
    setup(J);ro=None;s.frame_set(1);bpy.context.view_layer.update()
    if J in('plant','mid'):
        L=[o for o,k in G.items() if k==J];ro=np.zeros((len(L)+1,5),'f4')
        for i,o in enumerate(L):
            o.pass_index=i+1;q=wv(s,s.camera,o.matrix_world.translation);n=o.name;stiff=n.startswith(('Canopy_Branch','ROCK','BQ_Litter','BQ_Fungi')) or ('Liana' in n and 'Epi' not in n) or 'Vine' in n
            ro[i+1]=(q.x*4128,(1-q.y)*1512,max(o.dimensions) if o.dimensions else 0,0. if stiff else 1.,1. if n.startswith(('BQ_EpiMoss','BQ_Hang','BQ_GlowThreads','BQ_Amber','AST_Hang')) or 'Hang' in n or 'Moss' in n or 'Vine' in n else 0.)
    for i in ([k for k in fr if J!='leaves' or not(72<=k<100 or 260<=k<288)] if J in('falls','leaves') else [180]):   # 1인칭 구간은 건너뛴다
        fn=OUT+'%s_%04d.npz'%(J,i)
        if os.path.exists(fn):continue
        t=time.time();s.frame_set(i+1);crop=(0.,1.,0.,1.);r.use_border=False
        if J=='falls':
            q=np.array([wv(s,s.camera,o.matrix_world@Vector(b))[:2] for o,k in G.items() if k=='fall' and not o.hide_render for b in o.bound_box]);x0,x1=np.clip([q[:,0].min()-.01,q[:,0].max()+.01],0,1);crop=(float(x0),float(x1),0.,1.);r.use_border=r.use_crop_to_border=True;r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=crop
        tmp=OUT+'tmp_%s_%04d.exr'%(J,i);r.filepath=tmp;bpy.ops.render.render(write_still=True,layer='BG');q=parts(tmp);g=lambda e:next(x for k,x in q.items() if k.endswith(e));d=dict(rgba=np.stack([g('.Combined.'+c) for c in 'RGBA'],-1).astype('f2'),z=g('.Depth.Z').clip(0,900).astype('f2'),border=np.array(crop))
        if ro is not None:d.update(idx=np.rint(next(x for k,x in q.items() if 'ndex' in k)).astype('u2'),roots=ro)
        np.savez(fn[:-4]+'.part.npz',**d);os.replace(fn[:-4]+'.part.npz',fn);os.remove(tmp);print('SHOT',J,i,d['rgba'].shape,round(time.time()-t,1),flush=True)

"""Runs inside a new Blender window of its own.  Loads the film's calculated values (data.npz), shows them, and saves the picture of this window for every movie frame.  args: <from> <to> <step>"""
import bpy,sys,os,math,time,numpy as np,bmesh
from mathutils import Matrix,Vector,Quaternion
H='E:/GreenScreen_3D/BTS/parts/sim/';a_=sys.argv[sys.argv.index('--')+1:];V0,V1,VS=int(a_[0]),int(a_[1]),int(a_[2]);OUT=H+a_[3]+'/';os.makedirs(OUT,exist_ok=True)
D=dict(np.load(H+'data.npz'));C3=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]]);cv=lambda p:np.asarray(p,float)@C3.T
C=bpy.context;pf=C.preferences;pf.view.show_splash=False;pf.view.smooth_view=0;pf.filepaths.use_auto_save_temporary_files=False;pf.system.viewport_aa='16';pf.view.show_developer_ui=False
S=C.scene;S.frame_start,S.frame_end=139,157;S.render.resolution_x,S.render.resolution_y=1920,1080;S.render.fps=24
for o in list(bpy.data.objects):bpy.data.objects.remove(o)
def col(n):
    c=bpy.data.collections.new(n);S.collection.children.link(c);return c
G={n:col(n) for n in('Camera and plate','Muzzle track','Shot f147 particles','Shot f147 paths','Force test one chip','Dust','Wind field')}
def mat(n,c):m=bpy.data.materials.new(n);m.diffuse_color=(*c,1);m.roughness=.35;m.metallic=0;return m
def obj(n,d,g):o=bpy.data.objects.new(n,d);G[g].objects.link(o);return o
def mesh(n,V,F,m,g,front=False):
    me=bpy.data.meshes.new(n);me.from_pydata([tuple(v) for v in V],[],F);me.materials.append(m);o=obj(n,me,g);o.show_in_front=front;return o
def setv(o,V):o.data.vertices.foreach_set('co',np.asarray(V,'f4').ravel());o.data.update()
def sm(x):x=min(max(x,0.),1.);return x*x*(3-2*x)
# camera of the film
cam=obj('ShotCam (film)',bpy.data.cameras.new('ShotCam'),'Camera and plate');cam.data.display_size=.42;cam.data.sensor_width=36;S.camera=cam;cam.data.clip_start=.01;cam.data.passepartout_alpha=.75
def camR(t):
    x=min(max(t-130,0),68.999);i=int(x);f=x-i;R=D['cam'][i,:3,:3]*(1-f)+D['cam'][i+1,:3,:3]*f;U,_,Vt=np.linalg.svd(R);return U@Vt,D['F'][i]*(1-f)+D['F'][i+1]*f
def ray(t,u,v,z):R,F=camR(t);return R@np.array([(u-960)*z/F,-(v-540)*z/F,-z])
# plate and key: the picture stands at depth 5, the value the film's solver uses for the actor
def card(n,pre):
    me=bpy.data.meshes.new(n);me.from_pydata([(0,0,0),(1,0,0),(1,0,1),(0,0,1)],[],[(0,1,2,3)]);uv=me.uv_layers.new(name='UV');o=obj(n,me,'Camera and plate')
    for i in range(139,158):
        im=bpy.data.images.load(H+f'tex/{pre}{i}.png');im.alpha_mode='STRAIGHT';m=bpy.data.materials.new(f'{pre}{i}');m.use_nodes=True;t=m.node_tree.nodes.new('ShaderNodeTexImage');t.image=im;m.node_tree.nodes.active=t;m.diffuse_color=(1,1,1,1);me.materials.append(m)
    return o
PLATE,KEY=card('Plate (green screen)','p'),card('Actor key at depth 5','k')
def setcard(o,t,x0,x1,z):
    o.hide_viewport=bool(x1-x0<2)
    if o.hide_viewport:return
    q=[(x0,1080),(x1,1080),(x1,0),(x0,0)];setv(o,[cv(ray(t,u,v,z)) for u,v in q]);o.data.polygons[0].material_index=int(min(max(math.floor(t+1e-6),139),157))-139
    o.data.uv_layers[0].data.foreach_set('uv',np.array([(u/1920,1-v/1080) for u,v in q],'f4').ravel());o.data.update()
YEL=mat('track',(1.,.72,.05));CYA=mat('axis',(.10,.85,1.));PNK=mat('heart',(1.,.04,.38));PN2=mat('chip',(1.,.20,.50));TRL=mat('path',(1.,.30,.58));GRY=mat('ruler',(.55,.60,.68));WHT=mat('white',(.95,.95,.95));ORG=mat('path v',(.95,.95,.95));GRN=mat('path v drag',(1.,.72,.05));DF=mat('dust front',(1.,.62,.16));DB=mat('dust back',(.30,.62,1.));W0=mat('breeze',(.30,.42,.52));W1=mat('shot push',(.25,1.,.85))
def tube(n,P,r,m,g,front=False):
    c=bpy.data.curves.new(n,'CURVE');c.dimensions='3D';s=c.splines.new('POLY');s.points.add(len(P)-1);s.points.foreach_set('co',np.c_[cv(P),np.ones(len(P))].astype('f4').ravel());c.bevel_depth=r;c.bevel_resolution=2;c.use_fill_caps=True;c.materials.append(m);o=obj(n,c,g);o.show_in_front=front;return o
def text(n,s,m,size,g):
    c=bpy.data.curves.new(n,'FONT');c.body=s;c.font=FONT;c.size=size;c.align_x='LEFT';c.align_y='CENTER';c.materials.append(m);o=obj(n,c,g);o.show_in_front=True;return o
FONT=bpy.data.fonts.load('C:/Windows/Fonts/malgunbd.ttf')
# muzzle track
mz=lambda t:(lambda x:(lambda i,f:D['mz'][i]*(1-f)+D['mz'][i+1]*f)(int(x),x-int(x)))(min(max(t-130,0),38.999))
ax=lambda t:(lambda x:(lambda i,f:(lambda v:v/np.linalg.norm(v))(D['ax'][i]*(1-f)+D['ax'][i+1]*f))(int(x),x-int(x)))(min(max(t-130,0),38.999))
MK=[]
for i in range(140,148):
    R,F=camR(i);p=D['mz'][i-130]*.996;s=.028;w=.0042;q=[(-s,-w),(s,-w),(s,w),(-s,w),(-w,-s),(w,-s),(w,s),(-w,s)];o=mesh(f'muzzle f{i}',[cv(p+R@np.array([x,y,0])) for x,y in q],[(0,1,2,3),(4,5,6,7)],YEL,'Muzzle track',True);MK.append((i,o))
TRK=tube('muzzle track',np.array([mz(a) for a in np.arange(140,147.01,.1)]),.0028,YEL,'Muzzle track',True)
def arrow(n,m,r):
    V=[];F=[];k=16
    for x,rr in((0,r),(.80,r),(.80,r*2.9),(1.,0.)):
        for j in range(k):V.append((rr*math.cos(6.2832*j/k),rr*math.sin(6.2832*j/k),x))
    for a in range(3):
        for j in range(k):F.append((a*k+j,a*k+(j+1)%k,(a+1)*k+(j+1)%k,(a+1)*k+j))
    return mesh(n,V,F,m,'Muzzle track',True)
AX=arrow('barrel axis',CYA,.010)
def aim(o,p,d,l):
    z=Vector(cv(d)).normalized();o.matrix_world=Matrix.Translation(Vector(cv(p)))@z.to_track_quat('Z','Y').to_matrix().to_4x4()@Matrix.Diagonal((1,1,l,1))
# the film's heart mesh: its own builder code from life3d_cpu5.py
src=open('E:/GreenScreen_3D/AE/early/life3d_cpu5.py',encoding='utf8').read();g_={'np':np,'bmesh':bmesh,'math':math,'bpy':bpy};exec(src[src.index("rows=['..XX"):src.index("print('HEART")],g_)
bm=g_['shell'](1.,True);HM=[]
for m in(PNK,PN2):
    me=bpy.data.meshes.new('voxel heart (film)');bm.to_mesh(me);c=np.array(m.diffuse_color[:3]);[me.materials.append(x) for x in(mat(m.name+' lit',tuple(np.minimum(c*1.0+[0,.16,.16],1))),m,mat(m.name+' side',tuple(c*.62)),mat(m.name+' low',tuple(c*.36)))]
    for f in me.polygons:n=f.normal;f.material_index=0 if n.z>.75 or n.y>.75 else 3 if n.y<-.6 or n.z<-.75 else 2 if abs(n.x)>.7 else 1
    HM.append(me)
nh=int(D['nh'])+int(D['ns']);T=D['t'];PA=[];PT=[]
for k in range(len(D['M'])):
    big=k<nh;o=obj(('heart ' if big else 'chip ')+str(k),HM[0 if big else 1],'Shot f147 particles');ss=o.modifiers.new('s','SUBSURF');ss.levels=1;PA.append(o)
    n=np.where((D['Z'][k]>0)&(T>=147))[0];PT.append((n,tube(f'path {k}',D['M'][k][n][:,:3,3],.0032 if big else .0020,TRL,'Shot f147 paths')))
def part(t,only=None,vis=True):
    x=(t-T[0])*24;i=int(min(max(x,0),len(T)-2));f=x-i
    for k,o in enumerate(PA):
        z=D['Z'][k];on=vis and t>=147 and z[i]>0 and z[i+1]>0 and (only is None or k==only);o.hide_viewport=bool(not on)
        if not on:continue
        A=D['M'][k][i]*(1-f)+D['M'][k][i+1]*f;B=np.eye(4);B[:3,:3]=C3@A[:3,:3];B[:3,3]=C3@A[:3,3];o.matrix_world=Matrix(B.tolist())
def paths(t,vis=True):
    for n,o in PT:
        e=(t-T[n[0]])*24/max(len(n)-1,1);o.hide_viewport=bool(not vis or e<=0);o.data.bevel_factor_end=min(max(e,0.001),1.)
# force test: the same chip solved with speed only, speed and drag, speed drag and gravity (= film)
CH=int(os.environ.get('CHIP','11'));FT=[]
for q,m,s in(('M_v',ORG,'초속만'),('M_vd',GRN,'초속 + 저항'),('M',PNK,'+ 중력 = 본편 계산')):
    n=np.where((D['Z'][CH]>0)&(T>=147)&(D['Z'+q[1:]][CH]>0))[0];P=D[q][CH][n][:,:3,3];FT.append((n,P,tube('force '+q,P,.0050,m,'Force test one chip'),text('label '+q,s,m,.085,'Force test one chip'),obj('chip '+q,HM[1],'Force test one chip')))
    FT[-1][4].data=FT[-1][4].data.copy();FT[-1][4].data.materials.clear();FT[-1][4].data.materials.append(m)
def force(t,vis,rot):
    for n,P,o,l,h in FT:
        for x in(o,l,h):x.hide_viewport=not vis
        if not vis:continue
        e=min(max((t-T[n[0]])*24/(len(n)-1),.001),1.);o.data.bevel_factor_end=e;x=e*(len(P)-1);i=int(min(x,len(P)-2));f=x-i;p=P[i]*(1-f)+P[i+1]*f;pl=p;h.matrix_world=Matrix.Translation(Vector(cv(p)))@Matrix.Scale(.030,4);l.matrix_world=Matrix.Translation(Vector(cv(pl))+rot@Vector(LB[o.name[6:]]))@rot.to_matrix().to_4x4();l.hide_viewport=bool(e<.35)
FT[2][3].data.align_x='RIGHT'
LB={'M_v':(.05,.03,0),'M_vd':(.03,.085,0),'M':(-.06,-.045,0)}
# depth ruler and names
RU=[]
_i=int(np.argmin(abs(T-151.2)));KH=int(np.argmax([np.linalg.norm(D['M'][k][_i][:3,0])*(D['Z'][k][_i]>0) for k in range(20)]));HP=D['M'][KH][_i][:3,3];_R,_F=camR(151.2);_p=_R.T@HP;HD=float(-_p[2]);_u,_v=960+_p[0]*_F/HD,540-_p[1]*_F/HD
print('main heart',KH,'depth',HD,'film pixel',_u,_v,'solver Z',D['Z'][KH][_i])
# the ruler lies on the camera ray through the main heart, so the heart stands on its own computed depth
RU.append(tube('depth ruler',np.array([ray(151.2,_u,_v,d) for d in(3.5,5.)]),.0035,GRY,'Camera and plate'))
def lab(n,s,m,p,off,al):o=text(n,s,m,.085,'Camera and plate');o['p']=list(cv(p));o['off']=off;o.data.align_x=al;RU.append(o)
for d in(3.5,4.,4.5,5.):
    p=ray(151.2,_u,_v,d);RU.append(tube(f'tick {d}',np.array([p-np.array([0,.03,0]),p+np.array([0,.03,0])]),.0035,GRY,'Camera and plate'))
    if d in(3.5,5.):lab(f'depth {d}',f'{d:.1f}'+('\n배우 면' if d==5 else '\n카메라 쪽'),GRY,p,[-.01 if d==5 else 0.,-.13,0.],'LEFT' if d==5 else 'CENTER')
lab('heart depth',f'하트 {HD:.1f}',TRL,HP,[.19,.09,0.],'LEFT')
fr=[ray(147,u,v,5.) for u,v in((0,0),(1920,0),(1920,1080),(0,1080),(0,0))];FRM=tube('film frame at depth 5',np.array(fr),.004,GRY,'Camera and plate')
# dust: the particles the film's dust layer draws, coloured by the side of the actor plane they are drawn on
nd=D['dp'].shape[1];OF=np.array([(0,1,0),(0,-1,0),(0,0,1),(0,0,-1.)]);QF=[(0,2,4),(0,4,3),(0,3,5),(0,5,2),(1,4,2),(1,3,4),(1,5,3),(1,2,5)]
def octa(n,m,N,g):return mesh(n,np.zeros((N*6,3)),[tuple(6*k+x for x in f) for k in range(N) for f in QF],m,g)
DU=[octa('dust in front of the actor',DF,nd,'Dust'),octa('dust behind the actor',DB,nd,'Dust')]
def dpos(t):x=(t-D['dt'][0])*2;i=int(min(max(x,0),len(D['dt'])-2));f=x-i;jm=np.linalg.norm(D['dp'][i+1]-D['dp'][i],axis=1)<.6;return D['dp'][i]*(1-f)+D['dp'][i+1]*f,np.where(jm&(D['df'][i]>0)&(D['df'][i+1]>0),D['df'][i]*(1-f)+D['df'][i+1]*f,0)
def dust(t,k,tail=2.2,sc=1.):
    for o in DU:o.hide_viewport=bool(k<=0)
    if k<=0:return
    p,f=dpos(t);p0,f0=dpos(t-tail);p0=np.where((f0>0)[:,None],p0,p);R,F=camR(t);z=-(p@R)[:,2];r=np.clip(D['ds']*3.2,.008,.017)*k*sc*(f>0.02);d=p-p0;j_=np.linalg.norm(d,axis=1)>.9;p0=np.where(j_[:,None],p,p0);d=p-p0;L=np.linalg.norm(d,axis=1,keepdims=True);u=np.where(L>1e-5,d/np.maximum(L,1e-6),[1,0,0]);s=np.cross(u,[0,1.,.01]);s/=np.linalg.norm(s,axis=1,keepdims=True);w=np.cross(u,s);r=r[:,None]
    V=np.stack([p+u*r,p0-u*r,p+s*r,p-s*r,p+w*r,p-w*r],1)
    for o,m in zip(DU,(z<5,z>=5)):
        Q=np.where(m[:,None,None],V,p[:,None]);setv(o,cv(Q.reshape(-1,3)))
# wind field of the film on a level sheet through the muzzle
sel=(np.arange(len(D['wp']))%19+np.arange(len(D['wp']))//19)%2==0;m0=D['mz'][17];rd=np.hypot(D['wp'][:,0]-m0[0],D['wp'][:,2]-m0[2]);sel&=rd<1.75;FD=np.clip((1.75-rd[sel])/.5,.25,1)[:,None];D['wp']=D['wp'][sel];D['wv']=D['wv'][:,sel];D['wv0']=D['wv0'][:,sel];nw=len(D['wp']);WF=[(0,1,2,3),(4,5,6)];WA=[mesh(n,np.zeros((nw*7,3)),[tuple(7*k+x for x in f) for k in range(nw) for f in WF],m,'Wind field') for n,m in(('breeze from the falls',W0),('pressure of the shot',W1))]
def wind(t,k):
    for o in WA:o.hide_viewport=bool(k<=0)
    if k<=0:return
    x=(t-D['wt'][0])*4;i=int(min(max(x,0),len(D['wt'])-2));f=x-i;v=D['wv'][i]*(1-f)+D['wv'][i+1]*f;v0=D['wv0'][i]*(1-f)+D['wv0'][i+1]*f;h=v*[1,0,1];n=np.linalg.norm(h,axis=1,keepdims=True);u=h/np.maximum(n,1e-6);s=np.stack([-u[:,2],0*u[:,0],u[:,0]],1);q_=np.minimum((n/.30)**.6,1.25);l=k*(.030+.20*q_)*FD;w=(.0022+.0075*q_)*FD;P=D['wp']-u*l/2
    V=np.stack([P-s*w,P+u*l*.62-s*w,P+u*l*.62+s*w,P+s*w,P+u*l*.62-s*w*2.6,P+u*l,P+u*l*.62+s*w*2.6],1);push=np.linalg.norm(v-v0,axis=1)>.030
    for o,m in zip(WA,(~push,push)):setv(o,cv(np.where(m[:,None,None],V,P[:,None]).reshape(-1,3)))
# window
W=C.window_manager.windows[0];A=max(W.screen.areas,key=lambda a:a.width*a.height)
def setup():
    global A
    A=max([a for a in W.screen.areas if a.type=='VIEW_3D'],key=lambda a:a.width*a.height);r=[r for r in A.regions if r.type=='WINDOW'][-1]
    if len(W.screen.areas)>1:
        with C.temp_override(window=W,screen=W.screen,area=A,region=r):bpy.ops.screen.screen_full_area(use_hide_panels=False)
        A=max(W.screen.areas,key=lambda a:a.width*a.height)
    s=A.spaces.active;s.show_region_toolbar=False;s.show_region_ui=False;s.show_gizmo=False;h=s.shading;h.type='SOLID';h.light='FLAT';h.color_type='TEXTURE';h.background_type='VIEWPORT';h.background_color=(.022,.026,.034);h.show_shadows=False;h.show_cavity=False;h.show_object_outline=False
    o=s.overlay;o.show_floor=o.show_axis_x=o.show_axis_y=False;o.show_cursor=False;o.show_relationship_lines=False;o.show_extras=True;o.show_text=True;o.show_object_origins=False;s.clip_start=.02;s.clip_end=200
def ease_pose(v):
    """view: (blend from the film camera, turn about the muzzle, rise, distance, lens factor, target)"""
    K=[(0,0,0,0,1.),(50,0,0,0,1.),(84,0,0,0,1.18),(121,0,0,0,1.18),(158,-62,12,1,.92),(174,-64,11,1,.92),(190,-72,8,2.,1.25),(216,-73,8,2.,1.25),(240,-36,36,3.,.86),(275,-28,38,3.,.88)]
    for a,b in zip(K,K[1:]):
        if a[0]<=v<=b[0]:e=sm((v-a[0])/(b[0]-a[0]));return [x*(1-e)+y*e for x,y in zip(a[1:],b[1:])]
    return K[-1][1:]
TG=[None,cv([-.80,-.62,-4.45]),cv([-.62,-.60,-4.38]),cv([-.85,-.50,-4.55])]
def view(v,t):
    r=A.spaces.active.region_3d;r.view_perspective='PERSP'
    yaw,rise,off,zf=ease_pose(v);R,F=camR(t);q=Matrix((C3@R).tolist()).to_quaternion();fwd=q@Vector((0,0,-1));e1=sm((v-50)/34.);TG[0]=np.array((fwd*4.6).lerp(Vector(cv(ray(min(t,151.2),560,770,4.6))),e1))
    i=int(min(off,2));f=off-i;piv=Vector(TG[i]).lerp(Vector(TG[i+1]),f);D0=4.6+.8*min(off,1.)
    Q=Quaternion((0,0,1),math.radians(yaw))@q@Quaternion((1,0,0),math.radians(-rise));Q.normalize();r.view_rotation=Q;r.view_location=piv;r.view_distance=D0;A.spaces.active.lens=LENS*zf;return Q
LENS=2*70.4*.90
def state(v):
    """movie frame -> film time and what is shown"""
    if v<48:t=float(math.floor(140+7*sm(v/43.)+1e-6)) if v<44 else 147.   # the picture, the camera and the tracked values of the same film frame
    elif v<120:t=147+4.2*(v-48)/72.
    elif v<168:t=151.2
    elif v<216:t=147+4.6*sm((v-172)/36.)*1.
    else:x=v-216;t=145.9+1.1*x/16. if x<16 else 147+5.5*((x-16)/43.)**1.25
    return t
def apply(v):
    t=state(v);S.frame_set(int(t),subframe=t-int(t));R,F=camR(t);M=np.eye(4);M[:3,:3]=C3@R;cam.matrix_world=Matrix(M.tolist());cam.data.lens=F*36/1920
    wipe=1920*sm((v-47)/16.);side=v>=120;cam.hide_viewport=not side;setcard(PLATE,t,wipe,1920,5.004);setcard(KEY,t if v<216 else min(t,157),0,max(wipe,0),5.0)
    Q=view(v,t);s1=v<120
    for i,o in MK:o.hide_viewport=not(v<120 and t>=i-.001 and v<62)
    TRK.hide_viewport=v>=62;TRK.data.bevel_factor_end=min(max((t-140)/7.,.001),1.);AX.hide_viewport=v>=66;l=.10+.42*sm((v-14)/24.);tf=float(math.floor(t+1e-6));rr=R@camR(tf)[0].T;aim(AX,rr@mz(tf),rr@ax(tf),l)
    st=v<168;part(t,None,48<=v<168 or v>=216);paths(t,48<=v<168);force(t,168<=v<216,Q)
    ru=126<=v<168
    for o in RU:
        o.hide_viewport=not(ru and ('p' not in o or v>=(136 if o.name.startswith('heart') else 142)))
        if 'p' in o:o.matrix_world=Matrix.Translation(Vector(o['p'])+Q@Vector(o['off']))@Q.to_matrix().to_4x4()
    FRM.hide_viewport=v<122;k=sm((v-214)/10.);dust(t,k);wind(t,k)
t0=time.time();N=[V0];log=open(H+'log/'+a_[3].replace('/','_')+f'_{V0}.txt','w')
def tick():
    if N[0]==V0 and not getattr(tick,'ok',0):
        if time.time()-t0<2.5:return .2
        setup();tick.ok=1;return .6
    v=N[0]
    if v>V1:print('done',time.time()-t0,file=log,flush=True);bpy.ops.wm.quit_blender();return None
    if os.path.exists(OUT+f'{v:04d}.png') and os.path.getsize(OUT+f'{v:04d}.png')>20000:N[0]+=VS;return .001
    try:
        apply(v);r=[r for r in A.regions if r.type=='WINDOW'][-1]
        with C.temp_override(window=W,screen=W.screen,area=A,region=r):
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP',iterations=int(os.environ.get('IT','6')));bpy.ops.screen.screenshot(filepath=OUT+f'{v:04d}.png',check_existing=False)
        print(v,round(state(v),2),W.width,W.height,round(time.time()-t0,2),file=log,flush=True)
    except Exception as e:
        import traceback;traceback.print_exc(file=log);log.flush();bpy.ops.wm.quit_blender();return None
    N[0]+=VS;return .001
bpy.app.timers.register(tick,first_interval=.5)

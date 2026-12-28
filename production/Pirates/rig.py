# Sailmaker's bench. Inlaid crossbones, split enamel and raised perimeter seams.
def stencil():
    # SDF ink is authored here and packed into the file, independent of local paths.
    n=768
    y,x=np.mgrid[-1:1:complex(n),-1:1:complex(n)].astype('float32');u=np.abs(x)
    def poly(v):
        mask=np.zeros_like(x,dtype=bool)
        for (a,b),(c,d) in zip(v,v[1:]+v[:1]):
            if b!=d:mask^=((y>b)!=(y>d))&(u<a+(c-a)*(y-b)/(d-b))
        return mask
    def ell(a,b,w,h):return ((u-a)/w)**2+((y-b)/h)**2<=1
    crossed=np.zeros_like(x,dtype=bool)
    for s in [-1,1]:
        p=(x+s*.79*(y+.09))*.785;q=(y+.09-s*.79*x)*.785
        crossed|=((abs(p)<.89)&(abs(q)<.044))|((abs(p)-.879)**2+(abs(q)-.046)**2<.068**2)
    # tattered coin nimbus with eight engraved points
    radius=np.sqrt(x*x+(y-.053)**2);angle=np.arctan2(y-.053,x)
    medal=((abs(radius-.742)<.011)|(abs(radius-.699)<.006))&(np.cos(32*angle)>.03)
    medal|=(radius<.87)&(radius>.613)&(np.cos(8*angle)>.68+(radius-.613)*1.28)
    head=ell(0,.138,.438,.437)|poly([(0,.318),(.324,.344),(.421,.074),(.35,-.092),(.406,-.181),(.374,-.254),(.288,-.276),(.231,-.253),(.218,-.389),(.117,-.419),(0,-.439)])
    shadowhead=ell(0,.093,.489,.554)
    eyes=ell(.19,.015,.156,.151)&(y<.071+.68*(u-.15))
    nose=ell(.043,-.182,.048,.068)&(u<.035+(-.114-y)*.492)
    teeth=(abs(np.sin(32.1*u-1.57))<.239)&(y<-.299+.29*u*u)
    cracks=poly([(.063,.556),(.096,.478),(.127,.489),(.133,.394),(.201,.31),(.119,.381),(.11,.463),(.08,.452),(.048,.568)])
    head&=~(eyes|nose|teeth|cracks)
    ink=(crossed&~shadowhead)|head
    npix=np.random.default_rng(762).random((n,n)).astype('f')
    damage=np.clip(.85+.135*np.sin(x*18)*np.cos(y*23)+.073*np.sin(x*145-y*168)+.133*npix,0,1)
    mask=np.where(ink,damage,np.where(medal,.47*damage,0))
    mask=np.where(npix<.018,mask*.39,mask)
    image=bpy.data.images.new('Gilded Corsair device | packed stencil',n,n,alpha=False)
    image.colorspace_settings.name='Non-Color'
    image.pixels.foreach_set(np.stack([mask,mask,mask,np.ones_like(x)],axis=-1).astype('f').ravel());image.pack()
    m=sail.copy();m.name='HMS / Embroidered skull on charcoal twill';nt=m.node_tree;bs=nt.nodes.get('Principled BSDF')
    masknode=nt.nodes.new('ShaderNodeTexImage');masknode.image=image;masknode.location=(-800,659)
    mix=nt.nodes.new('ShaderNodeMixRGB');mix.location=(-113,467)
    paint=nt.nodes.new('ShaderNodeValToRGB');paint.location=(-472,588)
    paint.color_ramp.elements[0].position=.006;paint.color_ramp.elements[0].color=(.0,.0,.0,1)
    paint.color_ramp.elements[1].position=.926;paint.color_ramp.elements[1].color=(.825,.725,.482,1)
    e=paint.color_ramp.elements.new(.44);e.color=(.702,.282,.041,1)
    nt.links.new(masknode.outputs['Color'],paint.inputs[0])
    nt.links.new(masknode.outputs['Color'],mix.inputs[0]);nt.links.new(bs.inputs['Base Color'].links[0].from_socket,mix.inputs[1])
    nt.links.new(paint.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],bs.inputs['Base Color'])
    nt.links.new(paint.outputs[0],bs.inputs['Emission Color']);bs.inputs['Emission Strength'].default_value=.165
    return m
corsair=stencil()
def cloth_panel(name,a,b,c,d,billow=.35,kind='square',fabric=sail,phase=0.,shred=0.):
    # Corners run bottom leading, bottom trailing, top trailing, top leading.
    a,b,c,d=map(V,(a,b,c,d))
    q=Batch();flag=kind in ('flag','ribbon');main=kind=='main'
    nu,nv=(64,40) if main else ((42,18) if flag else (36,23))
    pts=[];weights=[];faces=[];slots=[];uv=[]
    def point(u,v):
        rim=a.lerp(d,v);leech=b.lerp(c,v)
        p=rim.lerp(leech,u)
        if flag:
            p.x-=shred*u**4*(.24*sin(16*v)+.09*sin(73*v)+.8*max(0.,1-abs(v-.51)*3.9))
            p.y+=.053*sin(8*u+phase)*u
            p.z+=.08*sin(4*u+phase)*u
        else:
            p.y-=billow*(sin(pi*u)**.74)*(.473+.527*sin(pi*v)**.8)
            p.y+=.011*cos(u*16*pi)*sin(pi*v)+.028*sin(14*v-5*u)*sin(pi*u)
            p.z+=.137*sin(pi*u)*(1-v)**2-.04*sin(pi*u)*v**2
            p.x-=.086*u**5*sin(pi*v)
            p.z+=shred*max(0.,sin(35*u)+.52*sin(72*u)-.5)*(1.-v)**8
        return p
    for v in np.linspace(0.,1.,nv+1):
        for u in np.linspace(0.,1.,nu+1):
            pts.append(point(u,v));uv.append((u,v))
    for j in range(nv):
        for i in range(nu):
            idx=j*(nu+1)+i
            if j==0 and shred>.06 and i%15 in (3,):continue
            faces.append((idx,idx+1,idx+nu+2,idx+nu+1))
    q.add(pts,faces,fabric)
    def seam(path,r,m):
        previous=len(q.v);tube([point(*t) for t in path],r,m,5,q)
        uv.extend(t for t in path for j in range(5))
    if kind!='ribbon':
        for a0 in (0.,1.):
            seam([(i/nu,a0) for i in range(nu+1)],.009 if flag else .015,trim if not flag else red)
            seam([(a0,j/nv) for j in range(nv+1)],.008 if flag else .015,rope)
        if not flag:
            for u in ((.028,.972) if kind!='jib' else (.045,.951)):
                seam([(u,j/nv) for j in range(nv+1)],.009,trim)
            for v in [.037,.956]:
                seam([(i/nu,v) for i in range(nu+1)],.008,trim)
            for u in np.arange(1,8)/8:
                seam([(u,j/nv) for j in range(nv+1)],.0048,steel)
            for u in np.arange(1,16)/16:
                for v in (.04,.94):
                    ball(point(u,v)-B*.007,(.015,.009,.015),gold,6,4,q);uv.extend([(u,v)]*30)
        # Weathered repairs and doubled zigzag stitching follow sail motion exactly.
        def sewn_patch(cx,cy,ru,rv,ang,col):
            def transform(i,j):
                return (cx+i*ru*cos(ang)-j*rv*sin(ang),cy+j*rv*cos(ang)+i*ru*sin(ang))
            coords=[transform(i,j) for j in np.linspace(-1,1,7) for i in np.linspace(-1,1,7)]
            q.add([point(u,v)-B*.013 for u,v in coords],grid(7,7,False),col)
            uv.extend(coords)
            for sgn in [-1,1]:
                for i in range(7):
                    z=-.91+i*.281
                    for s1,s2 in [[(z,sgn*.885),(z+.131,sgn*1.096)],[(sgn*.924,z),(sgn*1.075,z+.119)]]:
                        uv1,uv2=transform(*s1),transform(*s2)
                        tube([point(*uv1)-B*.018,point(*uv2)-B*.018],.005,thread,4,q)
                        uv.extend([uv1]*4+[uv2]*4)
        if name=='Foresail':
            sewn_patch(.31,.743,.111,.094,.163,sail)
            sewn_patch(.706,.163,.065,.082,-.209,coat)
        if name=='Mizzen':sewn_patch(.712,.61,.095,.121,-.107,sail)
        if name=='Jib':sewn_patch(.543,.201,.112,.061,-.181,sail2)
        if main:
            sewn_patch(.111,.158,.064,.059,.173,coat)
            sewn_patch(.867,.812,.074,.07,.082,sail2)
        if name in ('Foresail','Mizzen'):
            # hand-worked compass-rose and falling diamonds
            ys=.132 if name=='Foresail' else .219
            vert=[(.5,.491)]
            for j in range(16):
                v=pi*j/8
                rho=1. if j%4==0 else (.64 if j%2==0 else .224)
                vert.append((.5+.159*rho*cos(v),.491+ys*rho*sin(v)))
            for j in range(16):
                face=[vert[0],vert[j+1],vert[(j+1)%16+1]]
                q.add([point(u,v)-B*.02 for u,v in face],[(0,1,2)],trim if j%2 else bronze,False)
                uv.extend(face)
            for i in range(8):
                ang0=.25*pi*i+.037
                path=[(.5+.114*cos(t),.491+ys*.695*sin(t)) for t in np.linspace(ang0,ang0+.673,11)]
                tube([point(*pt)-B*.019 for pt in path],.006,trim,4,q)
                uv.extend(pt for pt in path for j in range(4))
    o=q.build(name)
    assert len(q.v)==len(uv)
    m=o.data
    tx=m.uv_layers.new(name='Inking')
    for li,l in enumerate(m.loops):
        u,v=uv[l.vertex_index]
        if main:tx.data[li].uv=((u-.5)*1.165+.5,(v-.5)*1.08+.486)
        elif kind=='flag':tx.data[li].uv=(min(1.,max(.0,(u-.278)*2.09+.5)),v)
        else:tx.data[li].uv=(u,v)
    basis=o.shape_key_add(name='Neutral camber')
    positions=np.array(q.v,dtype='f')
    u,v=np.array(uv).T
    for k in range(2):
        if flag:
            amp=(.166 if k==0 else .061)*(u**1.21)
            wave=phase+(6.87 if k==0 else 14.52)*u+(1.01 if k==0 else -3.)*v
            frequency=(22 if k==0 else 37)
        else:
            amp=billow*(.24 if k==0 else .093)*np.sin(np.pi*u)**.71*(.32+.68*np.sin(np.pi*v)**.67)
            wave=phase+u*(2.17 if k==0 else 9.1)+v*(1.4 if k==0 else -7.5)
            frequency=6 if k==0 else 16
        for j in range(2):
            key=o.shape_key_add(name=['Gust','Turbulence'][k]+str(j),from_mix=False);key.slider_min=-1
            w=wave+pi*.5*j
            delta=np.column_stack((.061*amp*np.cos(w),amp*np.sin(w),amp*(.581 if flag else .355)*np.cos(w)))
            key.data.foreach_set('co',(positions+delta).astype('f').ravel())
            for i in range(1,362,3 if flag else 5):
                key.value=cos(2*pi*frequency*(i-1)/360+pi*.5*j);key.keyframe_insert('value',frame=i)
    return o
for index,(x,z,r,dx) in enumerate([(-3.537,4.03,.064,.165),(-1.376,5.754,.093,.176),(2.397,3.879,.068,.112)]):
    floor=1.106 if index==2 else railz(x/4.6)
    p=V((x,.11,floor));q=V((x+dx,.11,z));v=(q-p).normalized()
    rod(p,q,r,spar,15,r2=.57*r)
    for t in [0,.038,.087,.201,.322,.51,.621,.695,.739,.886,.953,.996]:
        w=p.lerp(q,t);diameter=r*(1.22-.43*t)
        rod(w-v*.031,w+v*.031,diameter,brass,12)
        if t in (.087,.739,.953):
            for j in range(3):ring(w-v*(.035+.017*j),v,diameter,.011,thread,12)
    # small observation platform and lantern mounted at mainmast
    if index==1:
        m=p.lerp(q,.817)
        profile(m,C,[(-.113,.062),(-.037,.21),(.004,.249),(.169,.279),(.188,.275)],oak[4],16)
        for f in [-.035,.023,.171]:ring(m+C*f,C,.248+f*.17,.022,brass,19)
        ball(q+C*.037,(.058,.058,.091),glass,10)
    else:bulb(q+C*.087,.687)
    for s in (-1,1):
        top=p.lerp(q,.78)
        t=(x+.045)/4.511
        y=1. if index==2 else 0.
        def pin(a):
            return V((a,.85*s,1.186)) if index==2 else hull((a+.04)/4.511,1,s,.027)
        u=pin(x-.108);w=pin(x+.371)
        for bottom in [u,w]:
            ropeway(bottom,top,.013,.012)
            rod(bottom,bottom.lerp(top,.059),.029,brass)
            for j in [.072,.095]:ball(bottom.lerp(top,j),(.037,.037,.049),oak[2],8,4)
        for j in np.arange(.078,.714,.165/(top-u).length):
            ropeway(u.lerp(top,j),w.lerp(top,j),.0078,.008,thread)
# stays, triangular jib, fore gaff, great black mainsail and lateen mizzen
for start,end,thickness in [
    (tip,(-3.383,.1,3.96),.017),((-5.997,.015,1.014),(-3.392,.124,3.615),.012),
    ((-3.411,.106,3.944),(-1.205,.104,5.574),.014),
    ((-3.42,.11,3.248),(-1.248,.11,5.099),.011),
    ((-1.233,.11,5.184),(2.504,.106,3.822),.012),
    ((-1.204,.115,5.603),(2.511,.114,3.824),.015),
    ((2.511,.104,3.794),(4.429,.602,1.459),.019)]:
    ropeway(start,end,thickness,.032)
def gaff(p,q,r=.041):
    p,q=V(p),V(q);d=(q-p).normalized();rod(p-d*.093,q+d*.112,r,spar,11,r2=.71*r)
    for t in [.026,.126,.89,.985]:
        c=p.lerp(q,t);rod(c-d*.031,c+d*.031,r*1.163,brass,11)
        ring(c+d*.04,d,r*1.12,.008,thread,11)
gaff((-1.285,-.019,4.788),(2.09,-.286,4.437),.057)
gaff((-1.342,-.08,1.552),(2.205,-.369,1.962),.057)
gaff((-3.435,.056,3.568),(-1.816,-.136,3.821))
gaff((-3.539,.025,1.35),(-1.774,-.182,1.54))
gaff((2.461,.023,3.575),(4.587,-.269,3.105))
gaff((2.412,.0,2.175),(4.512,-.237,1.939))
cloth_panel('Great sail | the Lamplighter',(-1.289,-.08,1.567),(2.171,-.369,1.974),(2.079,-.286,4.414),(-1.219,-.018,4.756),.546,'main',corsair,1.4,.045)
cloth_panel('Foresail',(-3.477,.025,1.36),(-1.811,-.182,1.556),(-1.846,-.136,3.804),(-3.397,.05,3.543),.373,'square',sail2,5.2,.079)
cloth_panel('Jib',(-5.898,0,1.13),(-3.708,-.057,1.352),(-3.505,.041,3.63),(-3.538,.048,3.591),.232,'jib',sail,4.5,.011)
cloth_panel('Mizzen',(2.464,.03,2.187),(4.487,-.237,1.961),(4.546,-.269,3.079),(2.492,.023,3.548),.306,'square',sail2,.7,.093)
cloth_panel('Black Pennant | flying colours',(-1.215,.085,5.072),(.884,.003,5.172),(.884,.007,5.916),(-1.204,.08,5.738),.1,'flag',corsair,.06,.612)
for i,(x,z,l) in enumerate([(-3.37,3.999,.967),(2.521,3.806,1.361),(2.515,3.659,1.034)]):
    cloth_panel('Streamer • %02d'%i,(x,.086,z-.104),(x+l,.032,z+.062),(x+l,.034,z+.15),(x,.085,z),.1,'ribbon',red,1.823*i,.127)
for start,end in [((2.09,-.286,4.437),(2.493,.109,3.77)),((2.198,-.369,1.962),(2.19,-1.16,.328)),((-1.816,-.136,3.821),(-1.24,.11,4.473)),((4.587,-.269,3.105),(4.415,-.855,1.517)),((-3.539,.025,1.35),(-4.028,-.739,.451))]:
    ropeway(start,end,.014,.025)




# A high stern and sweeping cutwater. Surface positions use station, height fraction and side.
def railz(t):return .078+.54*max(0,-t)**3+.53*max(0,t)**3
def width(t):return .055+1.42*max(0,1.-abs(t-.045)**2.18)**.65 if t>-.945 else max(.045,.326+(t+.945)*5.15)
def hull(t,h,s,off=0.):
    xx=t*(3.55+.97*h**1.74)-.075*h
    z=-1.69+.44*t*t+(railz(t)+1.69-.44*t*t)*h
    ww=.061+width(t)*(.075+.945*sin((h**.78)*1.69))
    return V((xx,s*(ww+off),z))
def slab(lo,hi,a,b,s,matl,de=.05,offset=0.,k=timber,n=9):
    vv=[];ff=[]
    for j in range(n+1):
        t=lo+(hi-lo)*j/n
        vv.extend([hull(t,h,s,d) for h,d in [(a,offset-de),(a,offset),(b,offset),(b,offset-de)]])
    ff=grid(n+1,4)+[(3,2,1,0),(4*n,4*n+1,4*n+2,4*n+3)]
    if s<0:ff=[tuple(reversed(v)) for v in ff]
    k.add(vv,ff,matl,False)
for s in (-1,1):
    # staggered strakes and oxidized copper below the waterline
    for j in range(14):
        a=j/14;b=(j+1)/14
        divs=[-1.]+[t+.08*(j%3)+U(-.059,.059) for t in (-.81,-.36,.08,.46)]+[1.]
        for t,v in zip(divs,divs[1:]):
            m=rng.choice(oak) if j>=4 else (bronze if rng.random()>.21 else patina)
            slab(t,v,a+.0012,b-.0012,s,m,.071,(-.004 if j%2 else .002),n=8)
    for h,r,m,offset in [(1.,.059,brass,.016),(.991,.019,gold,.068),(.902,.047,steel,0),(.862,.016,gold,.024),(.574,.056,brass,.012),(.525,.019,gold,.027),(.355,.036,steel,.015),(.208,.025,brass,.015)]:
        tube([hull(t,h,s,offset) for t in np.linspace(-1.,1.,83)],r,m,8)
    for t in [-.975,-.935,-.856,-.731,-.569,-.391,-.198,.00,.196,.384,.567,.718,.838,.918,.982]:
        # bowed iron frames tie every plate back to the keel
        pts=[]
        for h in np.linspace(.018,1.,20):
            pts.extend([hull(t+it,h,s,off) for it,off in [(-.010,-.004),(.010,-.004),(.010,.047),(-.010,.047)]])
        ff=grid(20,4)
        if s>0:ff=[tuple(reversed(f)) for f in ff]
        iron.add(pts,ff,brass if abs(t)>.815 else steel,False)
        for h in (.122,.255,.425,.619,.798,.955):
            rivet(hull(t,h,s,.05),B*s,.021)
    for j in range(54):
        t=-.966+j*.0363
        rivet(hull(t,.579,s,.063),B*s,.018,steel)
    # brass-framed lit ports with muntins and hinge plates
    for jt,t in enumerate([-.798,-.65,-.481,-.3,-.103,.092,.286,.473,.646,.776,.88]):
        p=hull(t,.726,s,.028)
        u=(hull(t+.01,.726,s)-hull(t-.01,.726,s)).normalized()
        axis=V((-u.y*s,u.x*s,-.065)).normalized()
        if jt in (1,4,6):
            r=.15
            profile(p,axis,[(-.08,.185),(.028,.19),(.048,.162),(.19,.128),(.335,.118),(.35,.145),(.41,.141),(.423,.12)],steel,18)
            for a,w in [(.05,.161),(.19,.126),(.33,.132),(.408,.131)]:ring(p+axis*a,axis,w,.018,brass,18)
            rod(p+axis*.424,p+axis*.427,.099,shadow,17)
            continue
        r=.123 if jt in (0,10) else .138
        profile(p,axis,[(-.052,r*1.27),(.048,r*1.28),(.062,r*1.08)],steel,16)
        ring(p+axis*.065,axis,r,.023,gold,20)
        rod(p+axis*.062,p+axis*.067,r*.93,window if jt!=3 else brass,18)
        x,y,z=frame(axis)
        for vv in (x,y):
            rod(p+axis*.072-vv*r,p+axis*.072+vv*r,.014,dark,6)
        for ang in [pi*.25,pi*.75,pi*1.25,pi*1.75]:
            rivet(p+axis*.065+(x*cos(ang)+y*sin(ang))*r*1.15,axis,.014)
    # gunwales and fine safety line
    for t0,t1,count in [(-.996,-.62,7),(-.609,.515,17),(.53,.998,8)]:
        vv=np.linspace(t0,t1,count)
        for tj,t in enumerate(vv):
            p=hull(t,1,s,-.044)
            q=p+C*(.332+abs(t)**3*.1)
            rod(p,q,.029,brass,8);ring(q-C*.054,C,.031,.008,gold,9)
            if tj%3==0:ball(q+C*.017,(.047,.047,.045),gold,7,4)
        for j,h in enumerate([.172,.335]):
            tube([hull(t,1,s,-.044)+C*(h+abs(t)**3*.1) for t in vv],.031 if j else .015,brass if j else rope)
    # swept gold scroll inlay
    for v in [.634,.801]:
        tube([hull(t,v+.09*sin((t+.2)*4),s,.091) for t in np.linspace(-1,-.782,22)],.019,gold)
    # anchor stock, shank and flukes
    p=hull(-.692,.48,s,.21)
    arm=V((.205,.0,.526));y=B*s
    ring(p+arm,y,.084,.021,brass,16)
    rod(p+arm,p-arm*.66,.037,steel)
    rod(p+arm*.89-A*.194,p+arm*.89+A*.194,.027,brass)
    tube([p-arm*.26-A*.333,p-arm*.57-A*.174,p-arm*.73,p-arm*.66+A*.129,p-arm*.39+A*.27],.033,steel)
    for q in (-1,1):
        a=p-arm*.4+A*q*.288
        rod(a-C*.05,a+C*.118,.082,steel,5,r2=.009)
    ropeway(p+arm+C*.069,hull(-.595,1,s,.16),.026,.02)
# End faces & caulked wood deck
for t in (-1.,1.):
    pp=[hull(t,h,s) for h in np.linspace(0.,1.,28) for s in (-1,1)]
    ff=grid(28,2,False)
    if t<0:ff=[tuple(reversed(x)) for x in ff]
    timber.add(pp,ff,oak[2],False)
    for h in [.235,.578,.91,1.]:
        rod(hull(t,h,-1),hull(t,h,1),.035,brass)
    for s in (-1,1):tube([hull(t,h,s,.012) for h in np.linspace(0.,1.,29)],.056,gold)
tube([V((t*3.55,0,-1.735+.44*t*t)) for t in np.linspace(-1,1,33)],.125,oak[0],12)
for k in range(18):
    vv=[]
    for t in np.linspace(-1.,1.,73):
        p=hull(t,1,-1);q=hull(t,1,1)
        for j in (.021,.979):vv.append(p.lerp(q,(k+j)/18.))
    timber.add(vv,[tuple(reversed(f)) for f in grid(73,2,False)],deck if k%3 else oak[5],False)
# aftcastle, raised deck and outwardly curved gallery
block((3.35,0,.65),(2.05,1.68,.923),oak[1],k=timber)
for s in (-1,1):
    for j in range(5):
        x=2.48+j*.418
        block((x,s*.849,.776),(.35,.051,.437),window if j!=2 else flame)
        for z in (.574,.8,1.003):block((x,s*.889,z),(.382,.036,.027),steel)
        for d in (-.19,0,.19):block((x+d,s*.878,.781),(.035,.048,.438),brass)
    for z in [.53,1.036,1.16]:
        block((3.374,s*.875,z),(2.305,.112,.078),gold if z!=1.036 else steel)
    for x in [2.32,2.91,3.48,4.05,4.427]:
        rod((x,s*.867,1.17),(x,s*.867,1.51),.026,brass)
    rod((2.36,s*.867,1.512),(4.48,s*.867,1.512),.031,brass)
    for x in [2.282,4.435]:
        rod((x,s*.87,1.06),(x,s*.87,1.742),.043,steel)
        bulb((x,s*.87,1.849),.748)
    for j in (range(9) if s>0 else []):
        x=4.438; y=-.717+j*.18
        block((x,y,.796),(.074,.139,.382),window if j%4 else brass)
        block((x+.037,y,.799),(.032,.151,.028),steel)
block((3.368,0,1.116),(2.337,1.859,.135),oak[4])
for i in range(8):block((1.236+i*.148,.441,.195+.127*i),(.18,.753,.084),oak[4])
for y in (.048,.846):
    beam((1.175,y,.128),(2.292,y,1.045),(.083,.083),oak[0])
# Curved bow ram with ornate marlin figurehead
tip=V((-6.326,0,1.124));base=V((-3.56,0,.19));v=(tip-base).normalized()
rod(base,tip,.126,spar,15,r2=.049)
for t in (.095,.227,.264,.326,.382,.577,.633,.83,.879,.932,.994):
    p=base.lerp(tip,t);r=.138-.079*t
    rod(p-v*.025,p+v*.025,r,brass,14)
    ring(p,v,r,.007,gold,14)
for s in (-1,1):
    tube([(-3.64,.72*s,-.29),(-4.014,.41*s,-.19),(-4.42,.18*s,.08),(-4.77,.114*s,.451),(-5.012,.064*s,.635)],.047,brass)
    ropeway(tip,hull(-.83,.726,s,.107),.018,.021)
    for j in range(7):
        q=V((-4.143-.133*j,s*(.285-.032*j),.146+.095*j))
        rod(q,q+V((.416,s*.092,-.129-j*.014)),.065,gold,7,r2=.008)
    bulb((-4.035,s*.704,1.082),.903)
    rod((-4.035,s*.704,.57),(-4.035,s*.704,1.01),.035,brass)
ropeway(tip,(-3.6,0,-1.188),.026,.038)
profile((-4.788,0,.479),(-1.,0,.36),[(0,.142),(.249,.163),(.476,.104),(.812,.019)],brass,12)
for s in (-1,1):
    ball((-5.013,s*.133,.618),(.043,.026,.035),glass)
# Under-keel gimballed projector. Pivot and optical face have named children.
pivot=empty('Searchlight pan',body,(-3.173,-.46,-1.193))
direction=V((-.28,-.857,-.49)).normalized()
pivot.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
socket=empty('SEARCHLIGHT_SOCKET',pivot,(0,0,-.293),.12)
q=Batch()
profile(O,-C,[(-.235,.112),(-.214,.192),(-.102,.251),(.061,.244),(.171,.28),(.269,.303),(.286,.285)],steel,29,q)
for z,r in [(-.169,.233),(-.105,.257),(-.066,.253),(.066,.254),(.182,.285),(.26,.31)]:
    ring(-C*z,C,r,.017,brass,28,q)
rod(-C*.287,-C*.292,.252,lens,30,q)
for m in range(12):
    a=m*pi/6;v=V((cos(a),sin(a),0))
    rod(v*.261-C*.124,v*.299-C*.254,.019,bronze,6,q)
q.build('Fresnel | optical axis local minus Z',pivot)
rod((-3.173,-.46,-1.273),(-3.173,-.46,-.685),.137,brass)
for s in (-1,1):
    rod((-3.173+s*.257,-.46,-1.196),(-3.173+s*.239,-.46,-.788),.042,steel)



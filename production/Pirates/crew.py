# Four little corsairs at work. Clothing sewn on tapered elliptical lofts, sleeves hinged at shoulders.
def loft(k,rows,m,n=16):
    verts=[]
    for x,y,z,a,b in rows:
        for i in range(n):
            angle=i*2*pi/n;verts.append(V((x+a*cos(angle),y+b*sin(angle),z)))
    k.add(verts,grid(len(rows),n)+[tuple(reversed(range(n))),tuple((len(rows)-1)*n+i for i in range(n))],m)
def segment(k,p,q,r,s,m,n=10):
    p,q=V(p),V(q)
    profile(p,q-p,[(0,.81*r),((q-p).length*.18,r),((q-p).length*.81,s),((q-p).length,s*.85)],m,n,k)
def band(k,p,q,t,r,w,m):
    p,q=V(p),V(q);v=(q-p).normalized();c=p.lerp(q,t)
    rod(c-v*w*.5,c+v*w*.5,r,m,11,k)
def hand(k,p,r=.048):
    p=V(p);ball(p,(r*.91,r*.84,r*1.02),boots,10,6,k)
    for j in range(4):
        q=p+V((-.62*r,-.55*r,(j-1.5)*r*.354))
        rod(q,q+B*r*1.14,.185*r,skin,6,k)
def tricorne(k,c):
    p=V(c)
    profile(p,C,[(-.016,.117),(.023,.117),(.11,.091),(.129,.062)],coat,16,k)
    ring(p+C*.057,C,.107,.016,red,20,k)
    rows=[];lip=[]
    for q in range(3):
        for j in range(42):
            t=j*pi/21;curl=.5-.5*cos(3*t+pi)
            r=[.076,.14,.196+.028*curl][q]
            z=[-.024,-.018,.021+.091*(1.-curl)][q]
            v=p+V((r*cos(t),r*sin(t),z))
            rows.append(v)
            if q==2:lip.append(v)
    k.add(rows,grid(3,42),coat)
    tube(lip,.009,gold,5,k,True)
    # A swept crimson plume
    shaft=[]
    for i in range(14):
        t=i/13;v=p+V((.081+.226*t,-.061-.037*t,.082+.17*sin(t*1.61)))
        shaft.append(v)
        rod(v,v+V((.052,-.003,-.053))*(1-t*.75),.012*(1.-t*.64),red,6,k,r2=.003)
        rod(v,v+V((-.006,-.001,.044))*(1.-t*.88),.01,red,6,k,r2=.002)
    tube(shaft,.006,gold,5,k)
    ball(p+V((.079,-.101,.082)),(.023,.023,.032),gold,9,5,k)
def skull(k,chief,mode):
    ball((-.006,0,.013),(.102,.099,.121),skin,14,8,k)
    ball((-.089,0,-.016),(.031,.019,.024),skin,9,5,k)
    for s in [-1,1]:
        ball((-.01,.097*s,-.002),(.026,.016,.034),skin,8,5,k)
        ring((-.009,.106*s,-.032),B*s,.023,.005,gold,10,k,4)
        rod((-.088,.014*s,.011),(-.069,.077*s,.021),.009,dark,7,k)
        ball((-.088,.043*s,.006),(.009,.007,.006),dark,7,4,k)
    for i in range(7):
        a=(i-3)*.424;v=V((.089*cos(a),.092*sin(a),.05))
        rod(v,v+V((.024,.012*sin(a),-.166-.056*cos(a))),.029,boots,7,k,r2=.017)
    if chief:
        for j in range(9):
            p=V((-.083+.006*abs(j-4),.016*(j-4),-.041))
            rod(p,p+V((-.031,.002,-.121+abs(j-4)*.013)),.023,boots,7,k,r2=.005)
        tricorne(k,(0,0,.05))
        tube([(-.079,.064,.041),(-.099,.021,.042),(-.064,-.085,.032),(.031,-.097,.052)],.008,boots,5,k)
        ball((-.073,-.059,.008),(.027,.028,.03),dark,9,5,k)
    else:
        ball((.014,0,.079),(.121,.106,.081),red if mode!='wheel' else coat,14,7,k)
        ring((0,0,.056),C,.106,.017,red if mode!='wheel' else trim,15,k)
        for j in range(2):
            tube([(.09,0,.061),(.136,0,.063),(.201+.06*j,-.012,.005+j*.055),(.244+.059*j,0,-.078+j*.091)],.017,red,6,k)
        if mode=='wheel':
            for j in range(7):
                r=V((-.098+.008*abs(j-3),.021*(j-3),-.024))
                rod(r,r+V((-.023,0,-.082)),.021,oak[5],7,k,r2=.011)
def sword(k,p):
    p=V(p);v=V((-.961,-.02,.349)).normalized()
    rod(p-v*.12,p+v*.125,.016,boots,10,k);ball(p-v*.11,(.024,.021,.028),gold,9,6,k)
    rod(p+v*.082-C*.057,p+v*.082+C*.071,.012,gold,8,k)
    tube([p+v*.092-C*.03,p-C*.068,p-v*.084-C*.052,p-v*.11],.009,gold,6,k)
    pts=[]
    for i in range(11):
        t=i/10
        a=p+(.087+.585*t)*v+C*(.113*t*t*t)
        w=.025*(1.12-t**7)
        pts.extend([a-B*.007,a-C*w,a+B*.007,a+C*w])
    k.add(pts,grid(11,4),steel,False)
    tube([q for q in pts[3::4]],.006,bone,5,k)
def pirate(name,p,yaw,scale,mode,phase):
    chief=mode=='saber'
    man=empty(name,body,p);man.scale=(scale,)*3;man.rotation_euler.z=rad(yaw)
    legs=Batch()
    for s in [-1,1]:
        hip=V((0,.086*s,.673))
        foot=V((s*.119,.139*s,.047))
        knee=V((-.076+s*.083,.131*s,.357))
        segment(legs,hip,knee,.093,.072,coat)
        ball(knee,(.071,.074,.071),boots,10,6,legs)
        segment(legs,knee,foot,.068,.045,boots)
        band(legs,knee,foot,.185,.079,.064,oak[1])
        band(legs,knee,foot,.12,.079,.012,brass)
        ball(foot-A*.041,(.121,.059,.052),boots,11,6,legs)
        block(foot+V((-.037,0,-.038)),(.197,.111,.025),dark,None,legs)
    legs.build(name+' • sea boots',man)
    core=empty(name+' • weight shift',man,(0,0,.668))
    k=Batch()
    loft(k,[(.019,0,-.107,.131,.156),(0,0,.077,.116,.131),(-.012,0,.248,.151,.182),(-.025,0,.341,.116,.201),(-.016,0,.373,.096,.143),(-.009,0,.406,.069,.081)],coat if mode!='watch' else steel)
    loft(k,[(0,0,.002,.133,.147),(0,0,.076,.126,.145)],red if mode!='wheel' else brass)
    loft(k,[(0,0,.016,.137,.149),(0,0,.05,.134,.148)],boots)
    block((-.138,-.012,.036),(.013,.064,.043),gold,None,k)
    if chief or mode=='wheel':
        loft(k,[(.093,0,-.317,.184,.224),(.064,0,-.178,.171,.181),(.011,0,.007,.128,.156)],coat)
        loft(k,[(.091,0,-.322,.189,.23),(.092,0,-.294,.182,.226)],gold if chief else boots)
    for s in [-1,1]:
        tube([(-.111,s*.116,.366),(-.156,s*.075,.288),(-.154,s*.051,.175),(-.127,s*.025,.063)],.014,gold if chief else boots,6,k)
        for j in range(4):ball((-.153,.053*s,.119+j*.055),(.009,.009,.011),gold,6,4,k)
        if chief:
            ball((.004,.191*s,.356),(.117,.071,.039),gold,11,5,k)
            for j in range(7):
                a=V((.027*(j-3),s*.236,.362))
                rod(a,a-C*.081,.008,trim,5,k)
    rod((-.012,0,.318),(-.032,0,.464),.059,skin,10,k)
    ring((-.014,0,.393),C,.081,.029,red,14,k)
    k.build(name+' • coat & belts',core)
    head=Batch();skull(head,chief,mode)
    face=head.build(name+' • head',core);face.location=(-.041,0,.489)
    times=list(range(1,362,6))
    frames(core,'rotation_euler',[(i,(.043*sin(i*.104+phase),-.095+.084*sin(i*.079+phase),.163*sin(i*.048+phase))) for i in times])
    frames(face,'rotation_euler',[(i,(.037*sin(i*.12),-.106+.126*sin(i*.113+phase),.343*sin(i*.059+phase))) for i in times])
    for s in [-1,1]:
        k=Batch()
        # All arm coordinates relative to shoulder hinge.
        if mode=='saber' and s<0:elbow=V((-.175,-.105,-.137));wrist=V((-.417,-.169,.031))
        elif mode=='watch' and s<0:elbow=V((-.159,-.071,-.117));wrist=V((-.21,.141,.135))
        elif mode=='wheel':elbow=V((-.155,s*.044,-.137));wrist=V((-.356,s*.037,-.034))
        elif mode=='wave' and s<0:elbow=V((-.123,-.086,.157));wrist=V((-.122,-.117,.421))
        else:elbow=V((.028,s*.117,-.225));wrist=V((-.15,s*.015,-.312))
        ball(O,(.087,.084,.086),coat,10,6,k)
        segment(k,O,elbow,.085,.061,coat)
        ball(elbow,(.062,.063,.067),coat,9,6,k)
        segment(k,elbow,wrist,.065,.043,coat)
        band(k,elbow,wrist,.77,.061,.085,red if chief else boots)
        band(k,elbow,wrist,.897,.059,.015,gold)
        hand(k,wrist)
        if chief and s<0:sword(k,wrist)
        if mode=='watch' and s<0:
            pt=wrist+A*.079+C*.051
            profile(pt,-A,[(0,.026),(.105,.026),(.107,.033),(.241,.033),(.242,.044),(.402,.049),(.405,.056),(.471,.056)],brass,13,k)
            for a,r in [(0,.033),(.112,.039),(.239,.048),(.406,.06),(.473,.062)]:ring(pt-A*a,A,r,.006,gold,11,k)
            rod(pt-A*.471,pt-A*.478,.043,glass,13,k)
        arm=k.build(name+' • '+('port arm' if s<0 else 'other arm'),core)
        arm.location=(0,.188*s,.316)
        def gesture(i):
            t=i/24
            if chief and s<0:return (0.,.074+.447*sin(t*2.02+.5)+.127*sin(t*4.04),.083*sin(t*2.02))
            if mode=='watch' and s<0:return (0.,.039*sin(i*.14)-.82*max(0.,sin(t*1.33))**5,0.)
            if mode=='wheel':return (0.,s*.177*sin(t*1.39),0.)
            if mode=='wave' and s<0:return (.154*sin(i*.142),.438*sin(t*5.1)-.29,.158*sin(t*3.54))
            return (.069*sin(i*.092),.152*sin(i*.125+phase),0.)
        frames(arm,'rotation_euler',[(i,gesture(i)) for i in times])
pirate('The skipper • cutlass salute',(.087,-1.165,.081),17,1.067,'saber',.0)
pirate('Lookout • brass telescope',(-2.445,-.836,.174),9,.922,'watch',1.95)
pirate('Coxswain',(3.236,-.596,1.187),9,.915,'wheel',4.07)
pirate('Deck hand • rally',(1.454,-.831,.103),26,.853,'wave',3.092)
# mahogany helm with brass spokes
hp=V((2.918,-.581,2.009))
rod(hp-C*.802,hp,.046,spar,10)
rod(hp-A*.118,hp+A*.083,.069,brass,12)
q=Batch();ring(O,A,.236,.029,oak[4],27,q);ring(O,A,.26,.014,gold,27,q)
for i in range(8):
    v=V((0,cos(i*pi*.25),sin(i*pi*.25)))
    rod(O,v*.339,.016,brass,8,q)
    ball(v*.339,(.026,.027,.028),oak[3],8,5,q)
wheel=q.build('Helm • yaw correction');wheel.location=hp
frames(wheel,'rotation_euler',[(i,(.37*sin(i*1.39/24),.0,.0)) for i in range(1,362,6)])
# lashings, kegs, gunpowder and sea chests
for j,(x,y,r,z) in enumerate([(-.837,-.567,.185,.083),(-1.126,-.418,.154,.09),(-1.547,.64,.193,.113),(.693,.616,.173,.099),(1.916,-.641,.231,.135),(-2.944,.273,.201,.244)]):
    p=V((x,y,z))
    profile(p,C,[(r*a,r*w) for a,w in [(0,.81),(.313,.94),(1.,1.),(1.481,.98),(2.21,.846)]],oak[j%4+2],15)
    for height,w in [(.168,.923),(.55,1.),(1.564,.978),(2.132,.908)]:ring(p+C*r*height,C,w*r,.018,steel,15)
    for a in np.linspace(0,2*pi,12):
        v=V((cos(a),sin(a),0));tube([p+v*r*.838,p+v*r+C*r*1.1,p+v*r*.868+C*r*2.2],.005,oak[0],4)
for x,y in [(-.488,.139),(.773,-.363),(-1.875,-.013)]:
    p=V((x,y,.297));block(p,(.473,.469,.419),oak[4])
    for s in [-1,1]:
        for v in [-1,1]:block(p+V((.194*s,.236*v,0)),(.048,.024,.436),steel)
        beam(p+V((-.215,.245*s,-.161)),p+V((.212,.245*s,.175)),(.042,.027),oak[1])


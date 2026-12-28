# Balanced bow lift, lightweight forward rotor yokes kept outside the light cone.
for s in (-1,1):
    p=V((-1.325,s*1.832,-1.184))
    propeller(p,(.189,.283*s,.904),.692,-2.169*s,.024*s,'Fore lift • '+str(s))
    for i in [-1,1]:
        insert=p+V((i*.254,-.602*s,.16))
        for j in [-1,1]:
            anchor=V((-1.233+i*.672,.91*s,-.777+j*.397))
            rod(anchor,insert,.051,steel,10)
            for q in [.055,.812]:
                pt=anchor.lerp(insert,q);axis=(insert-anchor).normalized()
                rod(pt-axis*.053,pt+axis*.053,.066,brass,11)
        ropeway(hull(-.344+.106*i,.627,s,.07),p+V((i*.149,-.143*s,.26)),.018,.022)
    # Padded straightedge, block-and-tackle, coiled halyards and corner badges
    for t in [-.814,-.319,.413]:
        p0=hull(t,1,s,.06)
        for i in range(4):
            ring(p0+V((.012*i,.016*i*s,.075)),B,.119+i*.009,.014,thread if i in (1,2) else rope,18)
        ropeway(p0+C*.196,p0+V((.05,s*.03,-.226)),.018,.005)
        ball(p0+V((.05,s*.03,-.226)),(.039,.038,.059),brass)
    # clinker scars and clench nails
    for j in range(168):
        t=U(-.886,.917);h=U(.183,.857)
        if .61<h<.839:continue
        p0=hull(t,h,s,.009)
        q=hull(t+U(.003,.022),h+U(-.004,.004),s,.009)
        rod(p0,q,U(.002,.006),oak[5] if h>.327 else brass,5,r2=.001)
    for j in range(7):
        p0=hull(.538+j*.054,.93,s,.031)
        ball(p0,(.052,.026,.043),patina,9,5)
        rivet(p0+B*s*.026,B*s,.027,gold)
    for t in [-.915,-.883,-.842]:
        p0=hull(t,.924,s,.047)
        block(p0,(.077,.059,.169),red,M.Rotation(.71*s,3,'Z')@M.Rotation(.213,3,'Y'))
# The animated lens is local to searchlight gimbal. Grid follows the lamp.
scar=Batch()
for rad0 in (.086,.14,.168,.222,.255):
    ring(-C*.294,C,rad0,.004 if rad0<.2 else .008,brass if rad0>.20 else glass,36,scar)
for ang in [0.,pi*.5,pi,pi*1.5]:
    v=A*cos(ang)+B*sin(ang)
    rod(v*.171-C*.296,v*.284-C*.296,.008,steel,6,scar)
for j in range(18):
    v=A*cos(j*pi/9)+B*sin(j*pi/9)
    rivet(v*.278-C*.291,-C,.013,gold,scar)
scar.build('Searchlight • Fresnel louvers',pivot)
# stepped transom, day and night navigation bulbs
for s in [-1,1]:
    for j in range(6):
        x=4.391-.033*j; y=s*(.828-.067*j); z=.612-.091*j
        rod((x,y,z),(x+.172,y,z),.043,bronze,7)
        rivet((x+.178,y,z),A,.031)
    for x,z,t in [(-3.946,.759,-.876),(.95,.448,.211)]:
        p0=hull(t,1,s,.03)+C*.409
        rod(p0,p0+V((-.018,s*.148,.281)),.024,brass,9)
        bulb(p0+V((-.019,s*.148,.243)),.79)
# brass fittings lacing the prow. A tiny triangular cutwater.
for v in np.linspace(.336,.758,11):
    center=V((-3.56,0,.19)).lerp(tip,v)
    ring(center,tip-V((-3.56,0,.19)),.137-.079*v,.007,thread,11)


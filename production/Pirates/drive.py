# Brass-caged dragonfly screws, mechanical crank rods, rudder, ballast keel
def propeller(p,axis,r,speed,phase,name):
    p=V(p);axis=V(axis).normalized()
    hub=empty(name,body,p);hub.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
    mount=Batch();rotor=Batch()
    # Closed annular duct, rolled lips
    profile(O,C,[(z*r,w*r) for z,w in [(-.107,1.006),(-.078,1.064),(.076,1.055),(.109,1.027),(.09,.994),(-.095,.987),(-.107,1.006)]],bronze,56,mount,False)
    for z,w,m in [(-.113,1.008,gold),(.09,1.041,gold),(0,1.064,patina),(-.071,.988,steel),(-.037,1.061,steel)]:
        ring(C*z*r,C,w*r,.017*r,m,56,mount)
    for j in range(36):
        a=j*pi/18;e=V((cos(a),sin(a),0))
        rivet(e*1.058*r,e,.021*r,gold,mount)
        if j%3==0:
            rod(e*1.072*r-C*.028*r,e*1.072*r+C*.025*r,.021*r,glass,7,mount)
        if j%6==0:
            for t in [-1,1]:rod((e*.117+C*.229*t)*r,(e+V((-e.y,e.x,0))*.05+C*.076*t)*r,.024*r,brass,7,mount)
    profile(O,C,[(z*r,w*r) for z,w in [(-.387,.056),(-.29,.134),(-.224,.163),(.235,.153),(.297,.122),(.392,.034)]],steel,20,mount)
    for j in (-1,1):
        for a in (.101,.16,.205,.275):ring(C*a*r*j,C,(.165 if a<.261 else .139)*r,r*.024,brass,19,mount)
        ball(C*.383*r*j,(.076*r,.076*r,.051*r),glass,12,6,mount)
    for j in range(5):
        a=j*2*pi/5;arm=V((cos(a),sin(a),0));side=C.cross(arm)
        path=[]
        for t,w,d,z in [(.131,.052,.0,.006),(.29,.091,.007,.004),(.532,.123,.081,.009),(.79,.123,.149,.012),(.914,.064,.196,.005),(.937,.001,.231,.007)]:
            chord=side*cos(.615-.521*t)+C*sin(.615-.521*t)
            center=(arm*t+side*d+C*z)*r
            path.extend([center-chord*r*w-C*.012*r,center+chord*r*w-C*.012*r,center+chord*r*w+C*.012*r,center-chord*r*w+C*.012*r])
        rotor.add(path,grid(6,4),brass,False)
        tube([path[3+4*q] for q in range(6)],.013*r,gold,5,rotor)
        rod(path[16],path[17],.018*r,glass,6,rotor)
    mount.build('Duct • '+name,hub)
    rotor_obj=rotor.build('Screw • '+name,hub)
    frames(rotor_obj,'rotation_euler',[(1,(0,0,phase)),(361,(0,0,phase+speed*2*pi*15))])
for s in (-1,1):
    # lift fans on two reinforced fold-out arms
    p=V((3.207,s*2.261,.098))
    propeller(p,(-.27,s*.365,.91),.927,1.93*s+.019,2.1*s,'Lift • '+str(s))
    for n,x in enumerate((2.12,3.832)):
        a=V((x,s*.891,.701));b=V((x,s*.813,-.473))
        q=p+V((-.37 if not n else .32,-s*.82,.242))
        for v in (a,b):
            beam(v,q,(.097,.11),steel)
            rod(v,q,.061,bronze,9)
            for u in [.103,.197,.819,.91]:
                d=(q-v).normalized();tt=v.lerp(q,u)
                rod(tt-d*.03,tt+d*.03,.082,brass,10)
        ropeway(a,p+C*.331,.018,.009)
        ropeway(b,p-C*.312,.018,.014)
    # stern braces, painted stern ornaments and turnbuckles
    for x in [2.462,2.879,3.309,3.706,4.146,4.408]:
        z=max(.14,railz((x+.04)/4.52))
        beam((x,s*.855,1.043),(x,s*.856,z),(.064,.064),brass)
    for j in range(5):
        t=j/4;v=V((4.406-j*.018,s*(.768-.245*t),.44-.613*t))
        beam(v,V((4.717,s*.305,.11)),(.056,.046),brass)
    p=V((4.374,s*.487,.312))
    for v in [V((5.228,s*.226,.239)),V((4.986,s*.47,-.06))]:
        rod(p,v,.082,steel);rod(p+C*.432,v,.043,brass)
    tube([hull(t,.456,s,.054) for t in [.55,.613,.726,.80,.902,.971]]+[V((4.356,s*.702,.019)),V((4.637,s*.643,.476))],.049,bronze)
    for i in range(4):
        p=hull(.35+.043*i,.315,s,.104)
        v=V((.104,s*.082,-.209))
        rod(p-v*.75,p+v,.055,bronze,9)
        ring(p+v,v,.063,.013,brass,10)
        rod(p+v,p+v*1.026,.047,window,9)
    # braided rail between forward and aft winches
    for x,t in [(-2.313,-.5),(.737,.166)]:
        p=V((x,s*1.116,railz(t)))
        rod(p,p+C*.235,.118,spar,11)
        for j in range(6):ring(p+C*(.048+j*.023),C,.12,.015,thread,16)
        rod(p+C*.189,p+C*.239,.158,steel,11)
        rod(p+C*.237,p+C*.289,.073,brass,11)
propeller((5.191,0,.154),(1,0,.082),.993,-2.414,.0,'Pusher')
profile((4.31,0,.135),A,[(0,.256),(.249,.333),(.38,.318),(.507,.218),(.802,.172)],bronze,20)
for j in range(7):ring((4.584+j*.071,0,.136),A,.367-.032*j,.027,brass,20)
# swept steering skeg under the keel
spine=[(-2.85,-1.16),(-1.683,-1.673),(.177,-1.79),(1.73,-1.63),(2.91,-1.35),(3.611,-.993),(4.353,-.356),(4.862,-.232)]
for s in (-1,1):
    pts=[V((x,.077*s,z)) for x,z in spine]
    tube(pts,.057,bronze)
    tube([v-C*.106 for v in pts],.025,gold)
    for j in range(4):
        x=2.082+j*.352
        h=-1.28+.145*j
        a=V((x,.049*s,h));b=V((x+.915,s*.037,h-.166));q=V((x+.239,s*.237,h-.613-j*.028))
        iron.add([a,b,q],[(0,1,2)],patina,False)
        tube([a,q,b],.028,brass)


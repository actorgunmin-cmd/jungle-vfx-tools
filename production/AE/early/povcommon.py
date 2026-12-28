"""Shared by the first-person passes: gun pose with a readable tail in shot B, one shutter per frame, firing frames."""
import sys,math,numpy as np
from pathlib import Path
D=Path('E:/GreenScreen_3D/AE');sys.path[:0]=[str(D),str(D.parent/'Continuity'),str(D/'early')]
import viewmatch as vm, viewmatch_corrected as vc
IDX=vm.indices;F=1920*28/36.
def tail(i):
    """From f273 the head keeps its measured drop; the gun settles to a low ready inside the view instead of vanishing."""
    I=vc._in;roll=vc._H[int(i)][6]
    x=I(i,[(272,1042),(273,1050),(275,1064),(278,1058),(282,1036),(287,1040)])
    y=I(i,[(272,652),(273,676),(275,742),(278,790),(282,768),(287,728)])
    az=math.radians(I(i,[(272,9.),(275,11.),(280,15.),(287,17.)]));
    if rp.V3:az=math.radians(I(i,[(272,-15.),(276,-14.),(281,-17.),(287,-19.)]))      # stock stays on the same side as while firing
    el=math.radians(I(i,[(272,8.5),(273,5.),(275,-2.),(278,-6.),(282,-3.),(287,1.)]))
    d=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)])
    return vc._pt(x,y,1.),vc._axes(-d,roll*.8)
def pose(i,raw=False):
    if os.environ.get('POSE5')=='1':return pose5(i)
    m,g,grip,palm=vc.pose(i)
    if i<200:
        # arm 17 cm further out so thumb and grip are in the picture
        # user note 12/28: the gun looks at what it shoots. Muzzle lower and nearer the middle, bore on the raider; the rope fist leaves the frame
        x,y=960+F*m[0]/-m[2],540-F*m[1]/-m[2];x=1919-(905+.55*((1919-x)-1025));y=606+.55*(y-570);m=vc._pt(x,y,-m[2]+.17);C=CAM[i];e=C[:3,:3].T@(rp.aim(i)-C[:3,3])-m;e/=np.linalg.norm(e)
        k=sum(math.exp(-(i-b-1)/1.1) for b in rp.PLAN if i>b);az=math.atan2(e[0],-e[2]);el=math.asin(e[1])
        if rp.V3 and raw is not None and i<75:      # first frames of the cut: one steady aim, no single-frame hop of the stock
            q=[(math.atan2(-pose(j,None)[1][0,2],pose(j,None)[1][2,2]),math.asin(-pose(j,None)[1][1,2])) for j in range(72,77)];w=[math.exp(-.5*((j-i)/1.6)**2) for j in range(72,77)];u={72:1.,73:1.,74:.6}[int(i)];qa,qe=np.average(q,0,w);az,el=az*(1-u)+qa*u,el*(1-u)+qe*u
        el+=math.radians(.55*k) if not(rp.V3 and raw is None) else 0.;g=vc._axes(-np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)]),vc._H[int(i)][6]+1.2*k);m=m+np.array([0,.0018*k,.012*k])
        gx,gy=960+F*grip[0]/-grip[2],540-F*grip[1]/-grip[2];grip=vc._pt(-46+.18*(gx-250),-6+.25*(gy-172),-grip[2])
    if i>=200:
        x,y=960+F*m[0]/-m[2],540-F*m[1]/-m[2];x=1919-(870+.35*((1919-x)-455));y=622+.42*(y-520);z=-m[2]+.15;
        if rp.V3:x,y,z=calm(i)
        m=vc._pt(x,y,z);C=CAM[i];e=C[:3,:3].T@(rp.aim(i)-C[:3,3])-m;e/=np.linalg.norm(e)
        k=sum(math.exp(-(i-b-1)/1.1) for b in rp.PLAN if i>b>=200);az=math.atan2(e[0],-e[2]);el=math.asin(e[1])+math.radians(.55*k);g=vc._axes(-np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)]),vc._H[int(i)][6]*.6+1.2*k);m=m+np.array([0,.0014*k,.010*k])
        if i>273 and rp.V3:m,g=follow(i)
        elif i>273:
            w=min(1.,(i-273)/4.);w=w*w*(3-2*w);mt,gt=tail(i);m=m*(1-w)+mt*w
            if rp.V3:w=min(1.,(i-273)/8.);w=w*w*(3-2*w)
            z=-(g[:,2]*(1-w)+gt[:,2]*w);g=vc._axes(z/np.linalg.norm(z)*-1,vc._H[int(i)][6]*.7)
        if rp.V3 and i<=273 and not raw:m=keep(i,m,g)
        if rp.V3:gx,gy=960+F*grip[0]/-grip[2],540-F*grip[1]/-grip[2];grip=vc._pt(-60+.12*(gx-150)-0,-30+.2*(gy-150),-grip[2])      # as in A: the rope fist stays out of the picture
    return m,g,grip,palm
import os
P5=dict(x=.115,y=float(os.environ.get('P5Y','.057')),z=float(os.environ.get('P5Z','.99')))
def _p5(i):
    """camera-space offset of the bore line from the eye (final picture: right, down) and the muzzle distance"""
    C=CAM[i];e=C[:3,:3].T@(rp.aim(i)-C[:3,3]);e=e/-e[2];return e
DROP=lambda i:float(np.interp(i,[268,269,270,271,272,273,274,275,276,277,278,279,280,283,287],[0,.5,1.6,4.,7.9,12.4,17.2,21.9,26.8,31.7,36.5,41.1,46,60,68]))
def pose5(i):
    """true first person: the gun hangs right and below the eye, the bore runs away from the viewer onto the target; it trails the turning head a little"""
    i=int(i);a,b=(72,99) if i<200 else (260,287);W=[(j,math.exp(-.5*((j-i)/1.3)**2)) for j in range(max(a,i-3),min(b,i+3)+1)];e=sum(w*_p5(j) for j,w in W)/sum(w for _,w in W);e=.35*_p5(i)+.65*e
    lag=np.zeros(2)
    for k in range(1,5):
        j=max(i-k+1,a+1);R=CAM[j][:3,:3].T@CAM[j-1][:3,:3];lag+=np.array([-R[0,2],-R[1,2]])*.16*math.exp(-(k-1)/1.6)
    lag=np.clip(lag,-.022,.022);ex=959+F*e[0]*-1;xo=(1325-ex)/F*P5['z'];xo=.055+.02*math.log1p(math.exp(min(40,(xo-.055)/.02)));xo=min(xo,P5['x']+.02);xo=xo if os.environ.get('P5S')=='R' else -float(os.environ.get('P5X','.130'));o=np.array([-xo,-P5['y'],0.]);t=i-a
    o[0]+=.004*math.sin(.31*t);o[1]+=.005*math.sin(.47*t+1.)
    m=np.array([e[0]*P5['z'],e[1]*P5['z'],-P5['z']])+o+np.array([lag[0],lag[1],0]);T_=_p5(i);C=CAM[i];tg=C[:3,:3].T@(rp.aim(i)-C[:3,3]);d=tg-m;d/=np.linalg.norm(d)
    k=sum(math.exp(-(i-b_-1)/1.1) for b_ in rp.PLAN if i>b_ and (b_<200)==(i<200));az=math.atan2(d[0],-d[2]);el=math.asin(d[1])+math.radians(.7*k);d=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)])
    if i>268 and i>=200:          # as the actor does on the plate: from f269 the rifle swings down about the shoulder, at f276 it lies on the lower edge, then it is gone
        q=math.radians(DROP(i));pv=m-d*.78;az,el=math.atan2(d[0],-d[2]),math.asin(d[1])-q;d=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)]);m=pv+d*.78+np.array([0,-.016*max(0,i-274),0])
    m=m+np.array([0,.0025*k,.014*k]);_,g,grip,palm=vc.pose(i);rl=0.
    if MATCH and i<200:m,d,rl=hip(i,m,d)
    return m,vc._axes(-d,vc._H[i][6]*.5+(-3. if os.environ.get('P5S')=='R' else 3.)+1.*k+rl),(vc._pt(-900,-900,.5) if not(MATCH and i<200) else ROPE(i)[0]),(palm if not(MATCH and i<200) else ROPE(i)[1])
MATCH=os.environ.get('MATCH')=='1'          # match cut: the shot starts and ends in the hip hold of the third-person frames
_I=lambda i,ks:float(np.interp(i,[q[0] for q in ks],[q[1] for q in ks]))
HIP=[(72,1.),(73,.97),(74,.87),(75,.68),(76,.45),(77,.24),(78,.09),(79,0.),(94,0.),(95,.06),(96,.22),(97,.50),(98,.79),(99,.95)]
SWY=[(72,7.),(73,5.8),(74,3.9),(75,1.9),(76,.3),(77,-.7),(78,-.5),(79,0.),(94,0.),(95,.3),(96,1.2),(97,2.8),(98,4.6),(99,6.)]      # degrees: bore still swinging in from his right, a little past the aim, then still
def hip(i,m,d):
    w=_I(i,HIP);y=math.radians(_I(i,SWY));az,el=math.atan2(d[0],-d[2])-y,math.asin(d[1])+math.radians(1.6*w);n=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)]);pv=m-d*.5
    return pv+n*.5+np.array([.055*w,-.150*w,.05*w]),n,-7.*w
def ROPE(i):
    """raw picture: the rope hangs on his right (raw left), fist above the frame, foot of the rope swinging out as in the plate"""
    t=i-72.;sw=.010*math.sin(.21*t+.4)+.0035*math.sin(.57*t);tl=math.radians(9.+1.3*math.sin(.21*t+.1));dn=np.array([-math.sin(tl),-math.cos(tl),.10]);dn/=np.linalg.norm(dn);y=-dn;z=np.array([.25,.1,1.]);x=np.cross(y,z);x/=np.linalg.norm(x);z=np.cross(x,y)
    return np.array([-.188+sw,.335+.004*math.sin(.4*t),-.50]),np.stack([x,y,z],1)
def calm(i):
    """muzzle path without the single-frame drops of the measured head: weighted over the neighbouring frames, recoil is added afterwards"""
    q=[];w=[]
    for j in range(max(260,min(i,273)-4),min(273,i+4)+1):
        m=vc.pose(j)[0];x,y=960+F*m[0]/-m[2],540-F*m[1]/-m[2];q.append((1919-(870+.35*((1919-x)-455)),622+.42*(y-520),-m[2]+.15));w.append(math.exp(-.5*((j-min(i,273))/1.8)**2))
    return np.average(q,0,w)
HANDC=np.load(D/'early/hand_mh3.npz')['v'].astype(float).mean(0)*.001
def handpx(m,g):h=m+g@HANDC;return 1919-(960+F*h[0]/-h[2]),540-F*h[1]/-h[2]
LIMY=885.
def over_(m,g):
    e=(handpx(m,g)[1]-LIMY)/22.;return 22.*math.log1p(math.exp(min(e,40)))*-(m+g@HANDC)[2]/F
def keep(i,m,g):
    """the firing hand never leaves the picture: when the barrel rises the whole arm comes up with it (soft limit on the projected palm, eased over the neighbouring frames)"""
    w=[(j,math.exp(-.5*((j-i)/1.5)**2)) for j in range(max(260,i-4),min(273,i+4)+1)]
    return m+np.array([0,sum(k*over_(*pose(j,True)[:2]) for j,k in w)/sum(k for _,k in w),0])
def follow(i):
    """after the last shot: hand and gun stay where they fired. Speed at f273 dies out (no pose change), then the arm sinks a little and breathes; the gun trails the turning head by a few frames"""
    s=lambda f:(lambda q:np.array([960+F*q[0][0]/-q[0][2],540-F*q[0][1]/-q[0][2],-q[0][2],math.degrees(math.atan2(-q[1][0,2],q[1][2,2])),math.degrees(math.asin(-q[1][1,2])),vc._H[f][6]*.6]))(pose(f))
    p=s(273);v=np.clip((s(273)-s(270))/3.,[-14,-9,-.01,-.8,-.8,-9],[14,9,.01,.8,.8,9]);d=i-273.;e=1-math.exp(-d/2.6);q=p+v*2.6*e
    u=min(1.,d/14.);u=u*u*(3-2*u);w=min(1.,d/4.);b=math.sin(d*.42)*w
    q+=u*np.array([-18,95,0,-7.,-8.,0])+b*np.array([3.,5.,0,.25,-.35,0]);r=vc._H[int(i)][6]*.6*w+q[5]*(1-w)
    lag=np.zeros(2)
    for k in range(1,5):
        j=int(max(i-k+1,273));R=CAM[j][:3,:3].T@CAM[j-1][:3,:3];lag+=np.array([-R[0,2],R[1,2]])*F*.10*math.exp(-(k-1)/1.6)*min(1.,d/3.)
    lag=np.clip(lag,-26,26);az,el=math.radians(q[3]),math.radians(q[4]);dr=np.array([math.sin(az)*math.cos(el),math.sin(el),-math.cos(az)*math.cos(el)])
    return vc._pt(q[0]+lag[0],q[1]+lag[1],q[2]),vc._axes(-dr,r)
def recoil(t):
    """kick of the gun itself, continuous in time"""
    e=0.
    for b in IDX:
        if fired(b) and t>=b-.25:a=t-b+.25;e+=(1. if b%5==0 else .6)*min(1,a/.55)*math.exp(-max(0,a-.55)/1.25)
    return e
def view_kick(t):
    """last link of the chain, about two and a half frames behind the gun; pixels at the frame centre"""
    r=recoil(t-2.4);return 1.1*r*math.sin(t*1.3),3.4*r
def fired(b):return (not(os.environ.get('POSE5')=='1' and b>271)) and (72<=b<100 or 260<=b<274) and b%5 in(0,2,3)
import os
H=np.loadtxt(D/('early/head_smooth.csv' if os.environ.get('PLANV')=='3' and os.environ.get('OLDCAM')!='1' else 'head_check.csv'),delimiter=',');CAM={int(r[0]):r[1:].reshape(4,4) for r in H}
import raidplan as rp;rp.setup(CAM);rp.v3()
def _speed(i):
    s=0.
    for j in(i-1,i+1):
        if j not in CAM:continue
        q=CAM[i][:3,:3].T@CAM[j][:3,:3];s=max(s,F*math.sqrt(sum((q[k,2])**2 for k in(0,1))))
        a,b=pose(i)[0],pose(j)[0];s=max(s,F*np.hypot(a[0]/-a[2]-b[0]/-b[2],a[1]/-a[2]-b[1]/-b[2]))
    return s
def shutter(i):
    r=range(72,100) if i<200 else range(260,288)
    w=[math.exp(-.5*((j-i)/1.6)**2) for j in r]
    return float(sum(k*np.clip(17./max(_speed(j),1),.14,.34) for k,j in zip(w,r))/sum(w))
if __name__=='__main__':
    for i in IDX:print(i,round(_speed(i)),round(shutter(i),3),(960+F*pose(i)[0][0]/-pose(i)[0][2]).round(),(540-F*pose(i)[0][1]/-pose(i)[0][2]).round())

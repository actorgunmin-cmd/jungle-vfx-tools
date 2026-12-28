"""Shot A has something to shoot at: the corsair ship of the third-person view (Pirates/Ship.blend) with raiders swinging in.
Everything is placed in the world once, seen from frame 85 (x,y = final mirrored pixels, z metres)."""
import math,os,json,numpy as np
F=1920*28/36.;SPEED=5.5
unit=lambda v:v/np.linalg.norm(v)
def setup(CAM):
    global CAMS,SET
    CAMS=CAM;SET={}
    for k,ref,w in(('A',85,(1120,350,31.)),('B',272,(1215,225,27.))):
        C=CAM[ref];W=at(*w,ref);d=W-C[:3,3];d[2]=0;FW=unit(d);SET[k]=(C,W,FW,np.cross(FW,[0,0,1.]))
rng_=lambda t:(72,99) if t<200 else (260,287)
cl=lambda t:int(min(rng_(t)[1],max(rng_(t)[0],round(t))))          # nearest frame that has a camera, in the shot t belongs to
def at(x,y,z,i=85):C=CAMS[min(rng_(i)[1],max(rng_(i)[0],int(i)))];return C[:3,:3]@np.array([(1919-x-960)*z/F,(540-y)*z/F,-z])+C[:3,3]
SCALE=1.6      # a 19 m sloop, 31 m away; people are 1.75 m
def ship(t):
    """bow towards raw left; drifts closer, heaves and rolls slowly"""
    k='A' if t<200 else 'B';_,W,FW,RT=SET[k];s=t-(85 if k=='A' else 272);yaw=math.radians((-20 if k=='A' else -27)+1.0*math.sin(.05*s));x=RT*math.cos(yaw)+FW*math.sin(yaw);y=np.cross([0,0,1.],x);r=math.radians(1.6*math.sin(.08*t));z=unit(np.array([0,0,1.])+x*r);y=np.cross(z,x);y=unit(y);x=np.cross(y,z)
    M=np.eye(4);M[:3,:3]=np.stack([x,y,z],1)*SCALE;M[:3,3]=W-FW*.030*s+np.array([0,0,.10*math.sin(.09*t)+(2.1*(s/13.)**2 if k=='A' else -.165*s)]);return M
FEET={'skipper':(.36,-1.30,-1.64),'lookout':(-2.17,-1.05,-1.55),'cox':(3.51,-.85,-0.53),'deck':(1.72,-1.10,-1.62),'mate':(-1.05,-1.25,-1.62),'gunner':(2.45,-1.15,-1.62),'aft':(4.2,-.6,-0.53)}      # ship units; deck level + root offset
CHEST=1.22
CREW={k:(k,(x,y,z+CHEST/1.6)) for k,(x,y,z) in FEET.items()}
# shot: (kind, name or point in the frame-85 view, colour)
Y,G='yellow','green'
# points are where the shot is aimed in the picture of its own frame, so the gun sweeps calmly across the ship and double taps stay together
PLAN={72:('swing',(1000,436,14.9),Y),73:('hull',(1012,512,31.),None),75:('crew','deck',G),77:('swing',(1085,452,15.9),Y),78:('crew','skipper',Y),80:('swing',(1185,440,14.6),G),82:('crew','lookout',G),83:('swing',(1278,436,13.6),Y),
 85:('swing',(1262,418,13.3),G),87:('hull',(1200,526,31.),None),88:('swing',(1172,404,15.2),Y),90:('swing',(1110,392,14.3),G),92:('hull',(1056,530,31.),None),93:('swing',(1046,392,13.3),Y),95:('swing',(1050,402,12.3),G),97:('hull',(1080,500,31.),None),98:('hull',(1104,515,31.),None),
 260:('swing',(1360,555,13.6),Y),262:('hull',(1392,668,27.),None),263:('swing',(1392,560,14.9),G),265:('swing',(1340,520,13.1),Y),267:('hull',(1322,652,27.),None),268:('swing',(1250,515,14.2),G),270:('crew','deck',G),272:('swing',(1108,440,12.8),Y),273:('swing',(1072,398,14.4),G)}
PV=os.environ.get('PLANV','');V2=PV in('2','3');V3=PV=='3'
PLAN1=dict(PLAN);NEW={}
if V3:      # the gun sweeps along the rail in one calm line: every point is given by its height over the rail (px, + is down) in the picture of its own shot
    RL={72:('swing',1000,6,14.9,Y),73:('hull',1008,12),75:('crew','deck',G),77:('hull',1056,14),78:('crew','skipper',Y),80:('hull',1180,12),82:('crew','lookout',G),83:('air',1274,6),85:('hull',1250,28),87:('hull',1205,42),88:('swing',1178,38,15.,Y),90:('hull',1128,30),92:('swing',1086,18,13.4,G),93:('hull',1072,14),95:('swing',1062,14,12.6,Y),97:('hull',1074,30),98:('hull',1086,40),
        260:('swing',1370,4,13.6,Y),262:('hull',1384,22),263:('swing',1380,22,14.9,G),265:('hull',1350,34),267:('swing',1306,30,13.6,Y),268:('hull',1276,40),270:('swing',1204,52,13.4,G),272:('hull',1124,74),273:('swing',1088,84,13.6,Y)}
if V2 and not V3:      # one body at a time: hits at least three frames apart. Changed shots stay on the very same bore line, so the hands do not change
    for b in (77,80,83,85,90,93,265,268,272):NEW[b]=('air',None,None)      # passes over the rail and is lost in the mist
    for b,z,c in ((92,13.2,G),(267,13.6,Y),(270,13.4,G)):NEW[b]=('swing',z,c)
    PLAN.update(NEW);PLAN[95]=PLAN[95][:2]+(Y,);PLAN[273]=PLAN[273][:2]+(Y,)
def ray(b):
    import povcommon as pc
    m=pc.pose(b)[0];C=CAMS[b];o=C[:3,:3]@m+C[:3,3];return o,unit(target1(b)-o)
def fling(b,h,u,x):
    """centre of a raider x frames after the hit (m); gravity is real, 9.8 m/s2 at 24 fps"""
    g=np.random.default_rng(60+b);side=unit(np.cross(u,[0,0,1.]));V=u*g.uniform(.20,.30)+side*g.uniform(-.09,.09)+np.array([0,0,g.uniform(.07,.13)])
    return target(b,h)+V*(1-math.exp(-.07*x))/.07-np.array([0,0,.0085])*x*x
import json,os
_g='E:/GreenScreen_3D/AE/early/hullhitB.json'
_f='E:/GreenScreen_3D/AE/early/hullhit.json';STUCK={int(k):v for k,v in json.load(open(_f)).items()} if os.path.exists(_f) else {}
if os.path.exists(_g):STUCK.update({int(k):v for k,v in json.load(open(_g)).items()})
def _rail(b,x):
    R=[]
    for u in np.linspace(-6,6,25):
        C=CAMS[b];q=C[:3,:3].T@((ship(b+4)@np.r_[u,-1.6,-.9,1])[:3]-C[:3,3]);R.append((1919-(960+F*q[0]/-q[2]),540-F*q[1]/-q[2]))
    R.sort();return float(np.interp(x,*zip(*R)))
_v3=False
def v3():
    global _v3
    if V3 and not _v3:
        _v3=True;PLAN.clear();STUCK.clear();f='E:/GreenScreen_3D/AE/early/hullhit_v3.json'
        for b,r in RL.items():PLAN[b]=(r[0],r[1],r[2]) if r[0]=='crew' else (r[0],(r[1],_rail(b,r[1])+r[2],r[3] if r[0]=='swing' else 31. if b<200 else 25.),r[4] if r[0]=='swing' else None)
        if os.path.exists(f):
            STUCK.update({int(k):v for k,v in json.load(open(f)).items()})
            for b in [b for b in PLAN if PLAN[b][0]=='hull' and b not in STUCK]:PLAN[b]=('air',*PLAN[b][1:])
        PLAN1.clear();PLAN1.update(PLAN);STUCK1.clear();STUCK1.update(STUCK)
STUCK1=dict(STUCK)
_h='E:/GreenScreen_3D/AE/early/hullhit_v2.json'
if V2 and not V3:
    for b in NEW:STUCK.pop(b,None)
    if os.path.exists(_h):STUCK.update({int(k):v for k,v in json.load(open(_h)).items()})
def target(b,t=None):
    if b not in NEW:return target1(b,t)
    if b in STUCK:return (ship(b+4 if t is None else t)@np.array([*STUCK[b],1.]))[:3]
    o,d=ray(b);return o+d*(31. if PLAN[b][0]=='air' else PLAN[b][1])
def target1(b,t=None):
    k,p,c=PLAN1[b];t=b+4 if t is None else t
    if k=='swing':return at(*p,b)
    if k=='crew':return (ship(t)@np.array([*CREW[p][1],1.]))[:3]
    if b in STUCK1:return (ship(t)@np.array([*STUCK1[b],1.]))[:3]      # measured on the ship's own surface by hullcast.py
    X=at(*p,b);S=ship(b);return (ship(t)@np.linalg.inv(S)@np.array([*X,1.]))[:3]      # stuck in the ship, moves with it
def seen(b):
    M=CAMS[b];q=M[:3,:3].T@(target1(b)-M[:3,3]);return np.array([q[0]/-q[2],q[1]/-q[2],1/-q[2]])
def aim(t):
    """where the gun looks (world): exactly on the target when it fires, one calm curve through the picture in between"""
    B=sorted(b for b in PLAN if (b<200)==(t<200));P=np.array([seen(b) for b in B]);t0=t;t=min(max(t,B[0]),B[-1]);i=max(0,min(int(np.searchsorted(B,t,'right'))-1,len(B)-2));h=B[i+1]-B[i];u=(t-B[i])/h
    m=lambda k:(P[k+1]-P[k-1])/(B[k+1]-B[k-1]) if 0<k<len(B)-1 else np.zeros(3)
    q=(1+2*u)*(1-u)**2*P[i]+u*(1-u)**2*h*m(i)+u*u*(3-2*u)*P[i+1]+u*u*(u-1)*h*m(i+1);M=CAMS[cl(t0)];return M[:3,:3]@np.array([q[0]/q[2],q[1]/q[2],-1/q[2]])+M[:3,3]
